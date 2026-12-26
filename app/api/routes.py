"""FastAPI REST API routes for Agentic Medical RAG.

Architectural Mechanics:
- Request Validation: Pydantic schemas enforce type safety, payload limits, and documentation examples.
- Credential-Derived Auth & RBAC: Scoped API keys (API_KEY_SCOPES) bind verified `key_id`, `tenant_id`,
  and `role` (`admin`/`user`/`reader`) onto every request; backward-compatible with API_KEY / API_KEYS.
- Document Lifecycle: Safe PDF/TXT/MD/JSON upload (with scanned-PDF OCR fallback & encrypted/corrupt checks),
  paginated listing, and owner/tenant-enforced deletion with automatic BM25 invalidation.
- Persistence: Thread-safe SQLite store (WAL mode) for conversations, messages, feedback, and audit events.
- Multilingual Framing: English (en), Hindi (hi), and Marathi (mr) disclaimers/advisories via i18n helper.
- Observability: X-Request-ID correlation, structured JSON/text logs, and privacy-safe Prometheus /metrics.
- API Versioning: Exposes `/api/v1/*` routes alongside backward-compatible root endpoints.
"""

import tempfile
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    FastAPI,
    File,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.agents.medical_agent import MedicalAgent
from app.agents.orchestrator import create_medical_graph
from app.rag.ingestion import DocumentIngestionError, DocumentIngestor, IngestionSummary
from app.rag.retriever import MedicalRetriever
from app.utils.auth import Principal, authenticate_secret, is_auth_configured
from app.utils.config import settings
from app.utils.i18n import SUPPORTED_LANGUAGES, detect_language, get_localized
from app.utils.logger import get_logger, request_id_ctx
from app.utils.metrics import (
    AGENT_EVALUATIONS_TOTAL,
    HTTP_REQUEST_DURATION_SECONDS,
    HTTP_REQUESTS_TOTAL,
    INGESTION_CHUNKS_TOTAL,
    RETRIEVAL_DURATION_SECONDS,
    render_prometheus_metrics,
)
from app.utils.store import ApplicationStore

logger = get_logger("API")

_API_VERSION = "1.2.0"
_AUTH_EXEMPT_PATHS = {"/", "/health", "/ready", "/docs", "/openapi.json", "/redoc"}
_TRACKED_METRICS_PATHS = {
    "/",
    "/health",
    "/ready",
    "/query",
    "/evaluate-patient",
    "/documents",
    "/documents/ingest",
    "/documents/upload",
    "/conversations",
    "/feedback",
    "/audit",
    "/diagnostics",
    "/metrics",
}


class _SlidingWindowRateLimiter:
    """Thread-safe in-memory per-client sliding-window rate limiter (60s window)."""

    def __init__(self, limit_per_minute: int):
        self.limit = limit_per_minute
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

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
        "Production-hardened Clinical Decision Support & Medical Document Intelligence research API "
        "via stateful multi-agent workflows. Educational prototype — not a clinically validated medical device."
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
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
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


def _get_principal(request: Request | None) -> Principal:
    """Returns credential-derived Principal bound by middleware (or local-dev fallback for direct calls)."""
    if request is not None:
        p = getattr(request.state, "principal", None)
        if isinstance(p, Principal):
            return p
    return Principal(
        key_id="local-dev",
        tenant_id=settings.DEFAULT_TENANT_ID,
        role="admin",
        authenticated=False,
    )


def _require_write(principal: Principal) -> None:
    if not principal.can_write():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: write role ('user' or 'admin') required.",
        )


def _require_admin(principal: Principal) -> None:
    if not principal.is_admin():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: 'admin' role required.",
        )


def _normalize_metric_path(path: str) -> str:
    stripped = path.removeprefix("/api/v1")
    if stripped in _TRACKED_METRICS_PATHS:
        return stripped
    if stripped.startswith("/documents/"):
        return "/documents/{id}"
    if stripped.startswith("/conversations/"):
        return "/conversations/{id}"
    return "other"


@app.middleware("http")
async def security_and_observability_middleware(request: Request, call_next):
    raw_req_id = request.headers.get("X-Request-ID", "")
    request_id = raw_req_id if raw_req_id and len(raw_req_id) <= 128 else str(uuid.uuid4())
    request.state.request_id = request_id
    token = request_id_ctx.set(request_id)
    start_time = time.perf_counter()

    path = request.url.path
    norm_path = path.removeprefix("/api/v1")
    metric_path = _normalize_metric_path(path)
    is_upload = norm_path == "/documents/upload"
    max_body = (
        max(settings.MAX_REQUEST_BODY_BYTES, settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024 + 65536)
        if is_upload
        else settings.MAX_REQUEST_BODY_BYTES
    )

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
            if content_length > max_body:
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

        # 2. Credential-derived auth & scope binding (API_KEY_SCOPES / API_KEY / API_KEYS)
        if is_auth_configured() and norm_path not in _AUTH_EXEMPT_PATHS:
            provided = _extract_api_key(request)
            principal = authenticate_secret(provided)
            if principal is None:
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
            request.state.principal = principal
        else:
            request.state.principal = Principal(
                key_id="local-dev",
                tenant_id=settings.DEFAULT_TENANT_ID,
                role="admin",
                authenticated=False,
            )

        # 3. Optional per-client sliding-window rate limiting
        if settings.RATE_LIMIT_PER_MINUTE > 0 and norm_path not in _AUTH_EXEMPT_PATHS:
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
_retriever: MedicalRetriever | None = None
_workflow_app = None
_medical_agent: MedicalAgent | None = None
_ingestor: DocumentIngestor | None = None
_app_store: ApplicationStore | None = None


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


def get_store() -> ApplicationStore:
    global _app_store
    if _app_store is None:
        with _init_lock:
            if _app_store is None:
                _app_store = ApplicationStore()
    return _app_store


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
    embedding_mode: str = "neural"
    embedding_model: str = ""
    embedding_is_fallback: bool = False


class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        json_schema_extra={"example": "Treatment options for rising creatinine in T2D patient."},
    )
    patient_id: str | None = Field(
        default="PAT-2026-X88",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_\-\.]+$",
        json_schema_extra={"example": "PAT-2026-X88"},
    )
    language: str = Field(default="en", pattern=r"^(en|hi|mr)$")


class QueryResponse(BaseModel):
    query: str
    patient_id: str
    retrieved_docs: list[str]
    briefing: str
    diagnostics: dict[str, Any] | None = None
    language: str = "en"
    disclaimer: str | None = None


class EvaluationRequest(BaseModel):
    patient_id: str = Field(
        default="PAT-2026-X88",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_\-\.]+$",
        json_schema_extra={"example": "PAT-2026-X88"},
    )
    query: str | None = Field(
        default="Treatment for rising creatinine and high HbA1c",
        max_length=2000,
        json_schema_extra={"example": "Treatment for rising creatinine and high HbA1c"},
    )
    patient_history: str | None = Field(
        default=None,
        max_length=20000,
        json_schema_extra={
            "example": "Type 2 diabetes, creatinine 1.4 mg/dL, renal artery stenosis."
        },
    )
    conversation_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    language: str = Field(default="en", pattern=r"^(en|hi|mr)$")


class EvaluationResponse(BaseModel):
    patient_id: str
    verified: bool
    clinical_trends: list[str]
    contradictions: list[str]
    final_report: str | None
    citations: list[str]
    abstained: bool = False
    abstention_reason: str | None = None
    evidence_validation: dict[str, Any] | None = None
    llm_metrics: dict[str, Any] | None = None
    language: str = "en"
    disclaimer: str | None = None
    emergency_notice: str | None = None
    cross_lingual_note: str | None = None
    conversation_id: str | None = None
    message_id: str | None = None


class RawIngestRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=1_000_000)
    source_name: str = Field(default="manual_entry", min_length=1, max_length=200)
    document_id: str | None = Field(default=None, max_length=128, pattern=r"^[A-Za-z0-9_\-\.]+$")
    tenant_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="New Conversation", min_length=1, max_length=120)
    language: str = Field(default="en", pattern=r"^(en|hi|mr)$")


class FeedbackRequest(BaseModel):
    rating: str = Field(..., pattern=r"^(up|down)$")
    conversation_id: str | None = Field(default=None, max_length=64)
    message_id: str | None = Field(default=None, max_length=64)
    comment: str | None = Field(default=None, max_length=500)


# ------------------------------------------------------------------------------
# Core Route Handlers (Registered at root AND /api/v1)
# ------------------------------------------------------------------------------
router = APIRouter()


@router.get("/", tags=["Root"])
def root():
    """Root endpoint providing service metadata and API documentation URL."""
    return {
        "message": "Welcome to Agentic Medical RAG API",
        "documentation": "/docs",
        "api_v1": "/api/v1",
        "health": "/health",
        "ready": "/ready",
        "metrics": "/metrics" if settings.ENABLE_METRICS else None,
        "supported_languages": list(SUPPORTED_LANGUAGES.keys()),
        "version": _API_VERSION,
        "notice": get_localized("disclaimer", "en"),
    }


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    """Liveness probe verifying process responsiveness."""
    return HealthResponse(status="ok", version=_API_VERSION, environment=settings.ENVIRONMENT)


@router.get("/ready", response_model=ReadyResponse, tags=["Health"])
def ready():
    """Readiness probe verifying vector store accessibility."""
    try:
        retriever = get_retriever()
        count = retriever.vector_store.count()
        emb_fn = retriever.vector_store.embedding_function
        emb_mode = getattr(
            emb_fn, "embedding_mode", "mock_configured" if emb_fn.is_mock else "neural"
        )
        return ReadyResponse(
            ready=True,
            indexed_documents=count,
            vector_store_status="online",
            embedding_mode=emb_mode,
            embedding_model=emb_fn.model_identifier,
            embedding_is_fallback=bool(getattr(emb_fn, "is_fallback", False)),
        )
    except Exception as e:
        logger.error(f"Readiness check failed: {e.__class__.__name__}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service not ready: vector store dependency is unavailable.",
        ) from e


@router.post("/query", response_model=QueryResponse, tags=["CDS RAG"])
def query_rag(request: QueryRequest):
    """Executes single-turn RAG retrieval and medical briefing synthesis."""
    if not request.query.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Query cannot be empty or purely whitespace.",
        )

    lang = detect_language(request.query, request.language)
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
            language=lang,
            disclaimer=get_localized("disclaimer", lang),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error executing RAG query: {e.__class__.__name__}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during query execution. Check server logs with X-Request-ID.",
        ) from e


@router.post("/evaluate-patient", response_model=EvaluationResponse, tags=["Agentic Workflow"])
def evaluate_patient(request: EvaluationRequest, http_request: Request = None):  # type: ignore[assignment]
    """Executes stateful multi-agent LangGraph workflow for patient diagnostic evaluation."""
    principal = _get_principal(http_request)
    store = get_store()
    query_text = request.query or "Treatment for rising creatinine and high HbA1c"
    lang = detect_language(query_text, request.language)

    # Optional follow-up context resolution within owner-verified conversation
    conv_id = request.conversation_id
    contextual_history = request.patient_history or ""
    if conv_id:
        conv = store.get_conversation(conv_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        if not principal.can_access_tenant(conv["tenant_id"]):
            raise HTTPException(status_code=403, detail="Forbidden: cross-tenant access denied.")
        prior_user = [m["content"] for m in conv["messages"] if m["role"] == "user"][-3:]
        if prior_user and not contextual_history:
            contextual_history = "Prior conversation context: " + " | ".join(prior_user)

    try:
        workflow = get_workflow_app()
        initial_state = {
            "patient_id": request.patient_id,
            "patient_history": contextual_history,
            "clinical_trends": [],
            "query": query_text,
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
            "evidence_validation": None,
            "llm_metrics": None,
            "iteration_count": 0,
            "max_iterations": settings.MAX_AGENT_ITERATIONS,
        }

        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        for _ in workflow.stream(initial_state, config):
            pass

        final_state = workflow.get_state(config).values
        verified = bool(final_state.get("verified", False))
        abstained = bool(final_state.get("abstained", False))
        safety_flags = final_state.get("safety_flags", [])
        final_report = final_state.get("final_report", None)
        citations = final_state.get("citations", [])

        emergency_notice = (
            get_localized("emergency_notice", lang)
            if "EMERGENCY_RED_FLAG" in safety_flags
            else None
        )
        cross_lingual_note = get_localized("cross_lingual_note", lang) or None

        msg_id: str | None = None
        if conv_id:
            store.add_message(conv_id, "user", query_text, language=lang)
            saved_msg = store.add_message(
                conv_id,
                "assistant",
                final_report or "",
                citations=final_state.get("validated_citations", []),
                verified=verified,
                abstained=abstained,
                language=lang,
            )
            msg_id = saved_msg["message_id"]

        store.record_audit_event(
            tenant_id=principal.tenant_id,
            actor_id=principal.key_id,
            action="evaluate_patient",
            resource_type="workflow",
            resource_id=conv_id or None,
            status_code=200,
            detail=f"verified={verified} abstained={abstained} lang={lang}",
        )

        if settings.ENABLE_METRICS:
            outcome = "verified" if verified else ("abstained" if abstained else "safety_halt")
            AGENT_EVALUATIONS_TOTAL.labels(outcome=outcome).inc()

        return EvaluationResponse(
            patient_id=final_state.get("patient_id", request.patient_id),
            verified=verified,
            clinical_trends=final_state.get("clinical_trends", []),
            contradictions=final_state.get("contradictions", []),
            final_report=final_report,
            citations=citations,
            abstained=abstained,
            abstention_reason=final_state.get("abstention_reason", None),
            evidence_validation=final_state.get("evidence_validation", None),
            llm_metrics=final_state.get("llm_metrics", None),
            language=lang,
            disclaimer=get_localized("disclaimer", lang),
            emergency_notice=emergency_notice,
            cross_lingual_note=cross_lingual_note,
            conversation_id=conv_id,
            message_id=msg_id,
        )
    except HTTPException:
        raise
    except Exception as e:
        if settings.ENABLE_METRICS:
            AGENT_EVALUATIONS_TOTAL.labels(outcome="error").inc()
        logger.error(f"Error executing agentic evaluation: {e.__class__.__name__}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during agentic evaluation. Check server logs with X-Request-ID.",
        ) from e


@router.post("/documents/ingest", response_model=IngestionSummary, tags=["Knowledge Base"])
def ingest_raw_text(request: RawIngestRequest, http_request: Request = None):  # type: ignore[assignment]
    """Ingests raw clinical guideline or patient text into the vector knowledge base."""
    principal = _get_principal(http_request)
    _require_write(principal)
    tenant_id = principal.tenant_id
    if principal.is_admin() and request.tenant_id:
        tenant_id = request.tenant_id

    try:
        ingestor = get_ingestor()
        extra_meta = {"tenant_id": tenant_id, "owner_id": principal.key_id}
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
            get_store().record_document(
                document_id=summary.document_id,
                tenant_id=tenant_id,
                owner_id=principal.key_id,
                source_name=summary.source_filename,
                chunk_count=summary.chunks_created,
                ocr_used=summary.ocr_used,
            )
            get_store().record_audit_event(
                tenant_id=tenant_id,
                actor_id=principal.key_id,
                action="ingest_text",
                resource_type="document",
                resource_id=summary.document_id,
                status_code=200,
                detail=f"chunks={added}",
            )
        return summary
    except DocumentIngestionError as de:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(de)) from de
    except Exception as e:
        logger.error(f"Error during raw text ingestion: {e.__class__.__name__}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to ingest document. Check server logs with X-Request-ID.",
        ) from e


@router.post("/documents/upload", response_model=IngestionSummary, tags=["Knowledge Base"])
async def upload_document(http_request: Request, file: Annotated[UploadFile, File()]):
    """Uploads and indexes a PDF (with OCR fallback), TXT, MD, or JSON document."""
    principal = _get_principal(http_request)
    _require_write(principal)

    raw_name = (file.filename or "upload.txt").replace("\\", "/").split("/")[-1]
    filename = Path(raw_name).name
    suffix = Path(filename).suffix.lower()
    if suffix not in DocumentIngestor.SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{suffix}'. Allowed: {sorted(DocumentIngestor.SUPPORTED_EXTENSIONS)}",
        )

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty (0 bytes).")
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded file exceeds maximum allowed limit ({settings.MAX_UPLOAD_SIZE_MB} MB).",
        )

    tmp_path: Path | None = None
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / filename
            tmp_path.write_bytes(raw_bytes)
            ingestor = get_ingestor()
            summary, chunks = ingestor.process_file(
                tmp_path,
                extra_metadata={"tenant_id": principal.tenant_id, "owner_id": principal.key_id},
            )
            if chunks:
                retriever = get_retriever()
                added = retriever.vector_store.add_chunks(chunks)
                if added > 0:
                    retriever.invalidate_cache()
                    if settings.ENABLE_METRICS:
                        INGESTION_CHUNKS_TOTAL.inc(added)
                get_store().record_document(
                    document_id=summary.document_id,
                    tenant_id=principal.tenant_id,
                    owner_id=principal.key_id,
                    source_name=filename,
                    chunk_count=summary.chunks_created,
                    ocr_used=summary.ocr_used,
                )
            get_store().record_audit_event(
                tenant_id=principal.tenant_id,
                actor_id=principal.key_id,
                action="upload_document",
                resource_type="document",
                resource_id=summary.document_id,
                status_code=200,
                detail=f"ext={suffix} chunks={summary.chunks_created} ocr={summary.ocr_used}",
            )
            return summary
    except DocumentIngestionError as de:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(de)) from de
    except Exception as e:
        logger.error(f"Error during file upload ingestion: {e.__class__.__name__}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process uploaded document. Check server logs with X-Request-ID.",
        ) from e


@router.get("/documents", tags=["Knowledge Base"])
def list_documents(
    offset: int = 0,
    limit: int = 20,
    tenant_id: str | None = None,
    http_request: Request = None,  # type: ignore[assignment]
):
    """Returns knowledge base collection statistics and scoped paginated chunk metadata."""
    if offset < 0 or limit < 1 or limit > 100:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid pagination parameters: offset must be >= 0 and limit in [1, 100].",
        )
    principal = _get_principal(http_request)
    effective_tenant = tenant_id if (principal.is_admin() and tenant_id) else None
    if not principal.is_admin():
        if tenant_id and tenant_id != principal.tenant_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Forbidden: cross-tenant document listing denied.",
            )
        effective_tenant = principal.tenant_id

    try:
        retriever = get_retriever()
        total_chunks = retriever.vector_store.count()
        items: list[dict[str, Any]] = []
        if total_chunks > 0:
            where = {"tenant_id": effective_tenant} if effective_tenant else None
            fetched = retriever.vector_store.collection.get(
                where=where,
                include=["metadatas"],
                limit=limit,
                offset=offset,
            )
            ids = fetched.get("ids") or []
            metas = fetched.get("metadatas") or []
            for cid, meta in zip(ids, metas, strict=False):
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
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error listing documents: {e.__class__.__name__}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve document statistics.",
        ) from e


@router.delete("/documents/{document_id}", tags=["Knowledge Base"])
def delete_document(document_id: str, http_request: Request = None):  # type: ignore[assignment]
    """Safely deletes a document's chunks after verifying caller ownership/role."""
    principal = _get_principal(http_request)
    _require_write(principal)
    store = get_store()
    meta = store.get_document(document_id)
    if meta and not principal.can_access_tenant(meta["tenant_id"]):
        store.record_audit_event(
            tenant_id=principal.tenant_id,
            actor_id=principal.key_id,
            action="delete_document_denied",
            resource_type="document",
            resource_id=document_id,
            status_code=403,
        )
        raise HTTPException(
            status_code=403, detail="Forbidden: cannot delete another tenant's document."
        )

    retriever = get_retriever()
    deleted_chunks = retriever.vector_store.delete_document(document_id)
    deleted_meta = store.delete_document_meta(document_id)
    if deleted_chunks == 0 and not deleted_meta:
        raise HTTPException(status_code=404, detail="Document not found.")

    if deleted_chunks > 0:
        retriever.invalidate_cache()
    store.record_audit_event(
        tenant_id=principal.tenant_id,
        actor_id=principal.key_id,
        action="delete_document",
        resource_type="document",
        resource_id=document_id,
        status_code=200,
        detail=f"deleted_chunks={deleted_chunks}",
    )
    return {"document_id": document_id, "deleted_chunks": deleted_chunks, "status": "deleted"}


# --- Conversations & Feedback Endpoints ---
@router.post("/conversations", tags=["Conversations"])
def create_conversation(request: ConversationCreateRequest, http_request: Request = None):  # type: ignore[assignment]
    principal = _get_principal(http_request)
    _require_write(principal)
    conv = get_store().create_conversation(
        tenant_id=principal.tenant_id,
        owner_id=principal.key_id,
        title=request.title,
        language=request.language,
    )
    return conv


@router.get("/conversations", tags=["Conversations"])
def list_conversations(limit: int = 25, http_request: Request = None):  # type: ignore[assignment]
    principal = _get_principal(http_request)
    safe_limit = max(1, min(100, limit))
    return {"conversations": get_store().list_conversations(principal.tenant_id, limit=safe_limit)}


@router.get("/conversations/{conversation_id}", tags=["Conversations"])
def get_conversation(conversation_id: str, http_request: Request = None):  # type: ignore[assignment]
    principal = _get_principal(http_request)
    conv = get_store().get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    if not principal.can_access_tenant(conv["tenant_id"]):
        raise HTTPException(status_code=403, detail="Forbidden: cross-tenant access denied.")
    return conv


@router.delete("/conversations/{conversation_id}", tags=["Conversations"])
def delete_conversation(conversation_id: str, http_request: Request = None):  # type: ignore[assignment]
    principal = _get_principal(http_request)
    _require_write(principal)
    store = get_store()
    conv = store.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    if not principal.can_access_tenant(conv["tenant_id"]):
        raise HTTPException(status_code=403, detail="Forbidden: cross-tenant access denied.")
    store.delete_conversation(conversation_id)
    return {"conversation_id": conversation_id, "status": "deleted"}


@router.post("/feedback", tags=["Feedback"])
def submit_feedback(request: FeedbackRequest, http_request: Request = None):  # type: ignore[assignment]
    principal = _get_principal(http_request)
    store = get_store()
    fb = store.record_feedback(
        tenant_id=principal.tenant_id,
        owner_id=principal.key_id,
        rating=request.rating,
        conversation_id=request.conversation_id,
        message_id=request.message_id,
        comment=request.comment,
    )
    store.record_audit_event(
        tenant_id=principal.tenant_id,
        actor_id=principal.key_id,
        action="submit_feedback",
        resource_type="feedback",
        resource_id=fb["feedback_id"],
        status_code=200,
        detail=f"rating={request.rating}",
    )
    return fb


@router.get("/audit", tags=["Observability"])
def get_audit_events(limit: int = 50, http_request: Request = None):  # type: ignore[assignment]
    principal = _get_principal(http_request)
    _require_admin(principal)
    safe_limit = max(1, min(200, limit))
    return {"events": get_store().list_audit_events(limit=safe_limit)}


@router.get("/diagnostics", tags=["Observability"])
def get_diagnostics():
    """Returns runtime telemetry without exposing internal keys or sensitive content."""
    retriever = get_retriever()
    emb_fn = retriever.vector_store.embedding_function
    emb_mode = getattr(emb_fn, "embedding_mode", "mock_configured" if emb_fn.is_mock else "neural")
    return {
        "status": "operational",
        "version": _API_VERSION,
        "environment": settings.ENVIRONMENT,
        "mock_llm": settings.MOCK_LLM,
        "active_llm_provider": settings.active_llm_provider,
        "llm_model": (
            settings.OLLAMA_MODEL
            if settings.active_llm_provider == "ollama"
            else (
                "deterministic" if settings.active_llm_provider == "mock" else settings.MODEL_NAME
            )
        ),
        "embedding_mode": emb_mode,
        "embedding_model": emb_fn.model_identifier,
        "embedding_is_fallback": bool(getattr(emb_fn, "is_fallback", False)),
        "auth_enabled": is_auth_configured(),
        "rate_limit_per_minute": settings.RATE_LIMIT_PER_MINUTE,
        "retrieval_mode": settings.RETRIEVAL_MODE,
        "top_k": settings.RETRIEVAL_TOP_K,
        "similarity_threshold": settings.SIMILARITY_THRESHOLD,
        "min_dense_score": settings.MIN_DENSE_SCORE,
        "chunking_strategy": settings.CHUNKING_STRATEGY,
        "chunk_size": settings.CHUNK_SIZE,
        "chunk_overlap": settings.CHUNK_OVERLAP,
        "supported_languages": list(SUPPORTED_LANGUAGES.keys()),
    }


@router.get("/metrics", tags=["Observability"])
def get_metrics():
    """Exports privacy-safe Prometheus operational metrics."""
    if not settings.ENABLE_METRICS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Metrics endpoint is disabled.",
        )
    payload, content_type = render_prometheus_metrics()
    return Response(content=payload, media_type=content_type)


# Register both backward-compatible root paths and versioned /api/v1 paths
app.include_router(router)
app.include_router(router, prefix="/api/v1")
