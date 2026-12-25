"""FastAPI REST API routes for Agentic Medical RAG.

Architectural Mechanics:
- Request Validation: Pydantic schemas enforce type safety, payload limits, and documentation examples.
- Security Controls: Optional API-key auth (constant-time comparison), security headers, CORS
  hardening, request body size limits, optional sliding-window rate limiting, and sanitized errors.
- Request ID Middleware: Generates/propagates X-Request-ID and binds request_id_ctx for structured logs.
- Observability: Health/readiness probes, diagnostics, and privacy-safe Prometheus /metrics endpoint.
- Backward Compatibility: Preserves /health, /ready, /query, /evaluate-patient, and /documents contracts.
"""

from collections import deque
import hmac
import threading
import time
import uuid
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.agents.orchestrator import create_medical_graph
from app.agents.medical_agent import MedicalAgent
from app.rag.retriever import MedicalRetriever
from app.rag.ingestion import DocumentIngestor, IngestionSummary, DocumentIngestionError
from app.utils.config import settings
from app.utils.logger import get_logger, request_id_ctx
from app.utils.metrics import (
    AGENT_EVALUATIONS_TOTAL,
    HTTP_REQUESTS_TOTAL,
    HTTP_REQUEST_DURATION_SECONDS,
    INGESTION_CHUNKS_TOTAL,
    RETRIEVAL_DURATION_SECONDS,
    render_prometheus_metrics,
)

logger = get_logger("API")

_API_VERSION = "1.1.0"
_AUTH_EXEMPT_PATHS = {"/", "/health", "/ready", "/docs", "/openapi.json", "/redoc"}
_TRACKED_METRICS_PATHS = {
    "/",
    "/health",
    "/ready",
    "/query",
    "/evaluate-patient",
    "/documents",
    "/documents/ingest",
    "/diagnostics",
    "/metrics",
}


class _SlidingWindowRateLimiter:
    """Thread-safe in-memory per-client sliding-window rate limiter (60s window)."""

    def __init__(self, limit_per_minute: int):
        self.limit = limit_per_minute
        self._lock = threading.Lock()
        self._hits: Dict[str, deque[float]] = {}

    def allow(self, client_key: str) -> tuple[bool, int]:
        if self.limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            bucket = self._hits.setdefault(client_key, deque())
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                retry_after = max(1, int(60.0 - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0


_rate_limiter = _SlidingWindowRateLimiter(settings.RATE_LIMIT_PER_MINUTE)

# Initialize FastAPI instance
app = FastAPI(
    title="Agentic Medical RAG API",
    description=(
        "Production-hardened Clinical Decision Support research API via stateful multi-agent "
        "workflows. Educational/research prototype — not a clinically validated medical device."
    ),
    version=_API_VERSION,
)

# Hardened CORS Middleware: never combine wildcard origins with allow_credentials=True
_cors_origins = settings.cors_origins_list
_allow_creds = "*" not in _cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_allow_creds,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
)


def _apply_security_headers(response: Response) -> None:
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"


def _extract_api_key(request: Request) -> str:
    header_key = request.headers.get("X-API-Key", "").strip()
    if header_key:
        return header_key
    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return ""


@app.middleware("http")
async def security_and_observability_middleware(request: Request, call_next):
    raw_req_id = request.headers.get("X-Request-ID", "")
    request_id = raw_req_id if raw_req_id and len(raw_req_id) <= 128 else str(uuid.uuid4())
    request.state.request_id = request_id
    token = request_id_ctx.set(request_id)
    start_time = time.perf_counter()

    path = request.url.path
    metric_path = path if path in _TRACKED_METRICS_PATHS else "other"

    try:
        # 1. Request body size limit guard (Content-Length check)
        content_length_raw = request.headers.get("content-length")
        if content_length_raw:
            try:
                content_length = int(content_length_raw)
            except ValueError:
                response = JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "Invalid Content-Length header.", "request_id": request_id},
                )
                _apply_security_headers(response)
                response.headers["X-Request-ID"] = request_id
                return response
            if content_length > settings.MAX_REQUEST_BODY_BYTES:
                response = JSONResponse(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    content={
                        "detail": "Request payload exceeds maximum allowed size.",
                        "request_id": request_id,
                    },
                )
                _apply_security_headers(response)
                response.headers["X-Request-ID"] = request_id
                return response

        # 2. Optional API key authentication with zero-downtime key rotation (API_KEY / API_KEYS)
        if settings.auth_enabled and path not in _AUTH_EXEMPT_PATHS:
            provided = _extract_api_key(request)
            active_keys = settings.api_keys_list
            # Compare against every active key to avoid timing leaks on match position
            matched = False
            if provided:
                for key in active_keys:
                    if hmac.compare_digest(provided, key):
                        matched = True
            if not matched:
                response = JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content={
                        "detail": "Unauthorized: valid API key required.",
                        "request_id": request_id,
                    },
                )
                _apply_security_headers(response)
                response.headers["X-Request-ID"] = request_id
                return response

        # 3. Optional per-client sliding-window rate limiting
        if settings.RATE_LIMIT_PER_MINUTE > 0 and path not in _AUTH_EXEMPT_PATHS:
            client_ip = request.client.host if request.client else "unknown"
            allowed, retry_after = _rate_limiter.allow(client_ip)
            if not allowed:
                response = JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={
                        "detail": "Rate limit exceeded. Please retry later.",
                        "request_id": request_id,
                    },
                )
                response.headers["Retry-After"] = str(retry_after)
                _apply_security_headers(response)
                response.headers["X-Request-ID"] = request_id
                return response

        response = await call_next(request)
    except Exception as exc:
        logger.exception(f"Unhandled middleware error: {exc.__class__.__name__}")
        response = JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error.", "request_id": request_id},
        )
    finally:
        duration_sec = time.perf_counter() - start_time
        duration_ms = round(duration_sec * 1000.0, 2)
        request_id_ctx.reset(token)

    _apply_security_headers(response)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-MS"] = str(duration_ms)

    if settings.ENABLE_METRICS:
        HTTP_REQUESTS_TOTAL.labels(
            method=request.method,
            path=metric_path,
            status_code=str(response.status_code),
        ).inc()
        HTTP_REQUEST_DURATION_SECONDS.labels(
            method=request.method,
            path=metric_path,
        ).observe(duration_sec)

    return response


# Lazy-loaded singletons with thread-safe initialization
_init_lock = threading.Lock()
_retriever: Optional[MedicalRetriever] = None
_workflow_app = None
_medical_agent: Optional[MedicalAgent] = None
_ingestor: Optional[DocumentIngestor] = None


def get_retriever() -> MedicalRetriever:
    global _retriever
    if _retriever is None:
        with _init_lock:
            if _retriever is None:
                _retriever = MedicalRetriever()
    return _retriever


def get_workflow_app():
    global _workflow_app
    if _workflow_app is None:
        with _init_lock:
            if _workflow_app is None:
                _workflow_app = create_medical_graph(retriever=get_retriever())
    return _workflow_app


def get_medical_agent() -> MedicalAgent:
    global _medical_agent
    if _medical_agent is None:
        with _init_lock:
            if _medical_agent is None:
                _medical_agent = MedicalAgent(retriever=get_retriever())
    return _medical_agent


def get_ingestor() -> DocumentIngestor:
    global _ingestor
    if _ingestor is None:
        with _init_lock:
            if _ingestor is None:
                _ingestor = DocumentIngestor()
    return _ingestor


# ------------------------------------------------------------------------------
# Pydantic Request & Response Schemas
# ------------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str = Field(..., json_schema_extra={"example": "ok"})
    version: str = Field(..., json_schema_extra={"example": _API_VERSION})
    environment: str = Field(..., json_schema_extra={"example": "development"})


class ReadyResponse(BaseModel):
    ready: bool
    indexed_documents: int
    vector_store_status: str


class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        json_schema_extra={"example": "Treatment options for rising creatinine in T2D patient."},
    )
    patient_id: Optional[str] = Field(
        default="PAT-2026-X88",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_\-\.]+$",
        json_schema_extra={"example": "PAT-2026-X88"},
    )


class QueryResponse(BaseModel):
    query: str
    patient_id: str
    retrieved_docs: List[str]
    briefing: str
    diagnostics: Optional[Dict[str, Any]] = None


class EvaluationRequest(BaseModel):
    patient_id: str = Field(
        default="PAT-2026-X88",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_\-\.]+$",
        json_schema_extra={"example": "PAT-2026-X88"},
    )
    query: Optional[str] = Field(
        default="Treatment for rising creatinine and high HbA1c",
        max_length=2000,
        json_schema_extra={"example": "Treatment for rising creatinine and high HbA1c"},
    )
    patient_history: Optional[str] = Field(
        default=None,
        max_length=20000,
        json_schema_extra={
            "example": "Type 2 diabetes, creatinine 1.4 mg/dL, renal artery stenosis."
        },
    )


class EvaluationResponse(BaseModel):
    patient_id: str
    verified: bool
    clinical_trends: List[str]
    contradictions: List[str]
    final_report: Optional[str]
    citations: List[str]
    abstained: bool = False
    abstention_reason: Optional[str] = None
    evidence_validation: Optional[Dict[str, Any]] = None


class RawIngestRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=1_000_000)
    source_name: str = Field(default="manual_entry", min_length=1, max_length=200)
    document_id: Optional[str] = Field(default=None, max_length=128, pattern=r"^[A-Za-z0-9_\-\.]+$")
    tenant_id: Optional[str] = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")


# ------------------------------------------------------------------------------
# API Endpoints
# ------------------------------------------------------------------------------
@app.get("/", tags=["Root"])
def root():
    """Root endpoint providing service metadata and API documentation URL."""
    return {
        "message": "Welcome to Agentic Medical RAG API",
        "documentation": "/docs",
        "health": "/health",
        "ready": "/ready",
        "metrics": "/metrics" if settings.ENABLE_METRICS else None,
        "version": _API_VERSION,
        "notice": "Educational research prototype — not a clinically validated medical device.",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    """Liveness probe verifying process responsiveness."""
    return HealthResponse(status="ok", version=_API_VERSION, environment=settings.ENVIRONMENT)


@app.get("/ready", response_model=ReadyResponse, tags=["Health"])
def ready():
    """Readiness probe verifying vector store accessibility."""
    try:
        retriever = get_retriever()
        count = retriever.vector_store.count()
        return ReadyResponse(ready=True, indexed_documents=count, vector_store_status="online")
    except Exception as e:
        logger.error(f"Readiness check failed: {e.__class__.__name__}: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service not ready: vector store dependency is unavailable.",
        )


@app.post("/query", response_model=QueryResponse, tags=["CDS RAG"])
def query_rag(request: QueryRequest):
    """Executes single-turn RAG retrieval and medical briefing synthesis."""
    if not request.query.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Query cannot be empty or purely whitespace.",
        )

    try:
        agent = get_medical_agent()
        t0 = time.perf_counter()
        result = agent.query(
            query_text=request.query,
            patient_id=request.patient_id or "PAT-2026-X88",
        )
        if settings.ENABLE_METRICS:
            diag = result.get("diagnostics") or {}
            strategy = str(diag.get("strategy", settings.RETRIEVAL_MODE))
            RETRIEVAL_DURATION_SECONDS.labels(strategy=strategy).observe(time.perf_counter() - t0)
        return QueryResponse(
            query=result["query"],
            patient_id=result["patient_id"],
            retrieved_docs=result["retrieved_docs"],
            briefing=result["briefing"],
            diagnostics=result.get("diagnostics"),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error executing RAG query: {e.__class__.__name__}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during query execution. Check server logs with X-Request-ID.",
        )


@app.post("/evaluate-patient", response_model=EvaluationResponse, tags=["Agentic Workflow"])
def evaluate_patient(request: EvaluationRequest):
    """Executes stateful multi-agent LangGraph workflow for patient diagnostic evaluation."""
    try:
        workflow = get_workflow_app()
        initial_state = {
            "patient_id": request.patient_id,
            "patient_history": request.patient_history or "",
            "clinical_trends": [],
            "query": request.query or "Treatment for rising creatinine and high HbA1c",
            "retrieved_docs": [],
            "retrieved_chunks": [],
            "draft_briefing": "",
            "reasoning": "Starting diagnostic flow.",
            "verified": False,
            "abstained": False,
            "abstention_reason": None,
            "contradictions": [],
            "safety_flags": [],
            "final_report": "",
            "citations": [],
            "validated_citations": [],
            "iteration_count": 0,
            "max_iterations": settings.MAX_AGENT_ITERATIONS,
        }

        # Thread isolation for multi-turn state execution
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        for _ in workflow.stream(initial_state, config):
            pass

        final_state = workflow.get_state(config).values
        verified = bool(final_state.get("verified", False))
        abstained = bool(final_state.get("abstained", False))

        if settings.ENABLE_METRICS:
            outcome = "verified" if verified else ("abstained" if abstained else "safety_halt")
            AGENT_EVALUATIONS_TOTAL.labels(outcome=outcome).inc()

        return EvaluationResponse(
            patient_id=final_state.get("patient_id", request.patient_id),
            verified=verified,
            clinical_trends=final_state.get("clinical_trends", []),
            contradictions=final_state.get("contradictions", []),
            final_report=final_state.get("final_report", None),
            citations=final_state.get("citations", []),
            abstained=abstained,
            abstention_reason=final_state.get("abstention_reason", None),
            evidence_validation=final_state.get("evidence_validation", None),
        )
    except HTTPException:
        raise
    except Exception as e:
        if settings.ENABLE_METRICS:
            AGENT_EVALUATIONS_TOTAL.labels(outcome="error").inc()
        logger.error(f"Error executing agentic evaluation: {e.__class__.__name__}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during agentic evaluation. Check server logs with X-Request-ID.",
        )


@app.post("/documents/ingest", response_model=IngestionSummary, tags=["Knowledge Base"])
def ingest_raw_text(request: RawIngestRequest):
    """Ingests raw clinical guideline or patient text into the vector knowledge base."""
    try:
        ingestor = get_ingestor()
        extra_meta = {"tenant_id": request.tenant_id or settings.DEFAULT_TENANT_ID}
        summary, chunks = ingestor.process_raw_text(
            text=request.text,
            source_name=request.source_name,
            document_id=request.document_id,
            extra_metadata=extra_meta,
        )
        if chunks:
            retriever = get_retriever()
            added = retriever.vector_store.add_chunks(chunks)
            if added > 0:
                retriever.invalidate_cache()
                if settings.ENABLE_METRICS:
                    INGESTION_CHUNKS_TOTAL.inc(added)
        return summary
    except DocumentIngestionError as de:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(de))
    except Exception as e:
        logger.error(f"Error during raw text ingestion: {e.__class__.__name__}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to ingest document. Check server logs with X-Request-ID.",
        )


@app.get("/documents", tags=["Knowledge Base"])
def list_documents(
    offset: int = 0,
    limit: int = 20,
    tenant_id: Optional[str] = None,
):
    """Returns knowledge base collection statistics and optional paginated chunk metadata."""
    if offset < 0 or limit < 1 or limit > 100:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid pagination parameters: offset must be >= 0 and limit in [1, 100].",
        )
    try:
        retriever = get_retriever()
        total_chunks = retriever.vector_store.count()
        items: List[Dict[str, Any]] = []
        if total_chunks > 0:
            where = {"tenant_id": tenant_id} if tenant_id else None
            fetched = retriever.vector_store.collection.get(
                where=where,
                include=["metadatas"],
                limit=limit,
                offset=offset,
            )
            ids = fetched.get("ids") or []
            metas = fetched.get("metadatas") or []
            for cid, meta in zip(ids, metas):
                m = meta or {}
                items.append(
                    {
                        "chunk_id": cid,
                        "document_id": m.get("document_id"),
                        "source": m.get("source"),
                        "section": m.get("section"),
                        "page_number": m.get("page_number"),
                        "tenant_id": m.get("tenant_id", settings.DEFAULT_TENANT_ID),
                    }
                )
        return {
            "collection_name": retriever.vector_store.collection_name,
            "total_chunks": total_chunks,
            "retrieval_strategy": retriever.retrieval_mode,
            "offset": offset,
            "limit": limit,
            "returned": len(items),
            "documents": items,
        }
    except Exception as e:
        logger.error(f"Error listing documents: {e.__class__.__name__}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve document statistics.",
        )


@app.get("/diagnostics", tags=["Observability"])
def get_diagnostics():
    """Returns runtime telemetry without exposing internal keys or sensitive content."""
    return {
        "status": "operational",
        "environment": settings.ENVIRONMENT,
        "mock_llm": settings.MOCK_LLM,
        "auth_enabled": settings.auth_enabled,
        "rate_limit_per_minute": settings.RATE_LIMIT_PER_MINUTE,
        "retrieval_mode": settings.RETRIEVAL_MODE,
        "top_k": settings.RETRIEVAL_TOP_K,
        "similarity_threshold": settings.SIMILARITY_THRESHOLD,
        "chunking_strategy": settings.CHUNKING_STRATEGY,
        "chunk_size": settings.CHUNK_SIZE,
        "chunk_overlap": settings.CHUNK_OVERLAP,
    }


@app.get("/metrics", tags=["Observability"])
def get_metrics():
    """Exports privacy-safe Prometheus operational metrics."""
    if not settings.ENABLE_METRICS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Metrics endpoint is disabled.",
        )
    payload, content_type = render_prometheus_metrics()
    return Response(content=payload, media_type=content_type)
