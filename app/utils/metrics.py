"""Privacy-safe Prometheus observability metrics for Agentic Medical RAG.

Strictly avoids high-cardinality or sensitive labels: no patient IDs, no queries,
no prompts, no retrieved document text, and no credentials are ever recorded.
"""

from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

HTTP_REQUESTS_TOTAL = Counter(
    "medical_rag_http_requests_total",
    "Total HTTP requests processed by the API service",
    ["method", "path", "status_code"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "medical_rag_http_request_duration_seconds",
    "HTTP request processing duration in seconds",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

RETRIEVAL_DURATION_SECONDS = Histogram(
    "medical_rag_retrieval_duration_seconds",
    "Document retrieval latency in seconds by strategy",
    ["strategy"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

AGENT_EVALUATIONS_TOTAL = Counter(
    "medical_rag_agent_evaluations_total",
    "Total multi-agent workflow evaluations by terminal outcome",
    ["outcome"],  # verified | abstained | safety_halt | error
)

INGESTION_CHUNKS_TOTAL = Counter(
    "medical_rag_ingestion_chunks_total",
    "Total guideline chunks ingested via API",
)


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Serializes active Prometheus registry metrics in exposition format."""
    return generate_latest(), CONTENT_TYPE_LATEST
