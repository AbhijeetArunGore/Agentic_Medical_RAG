# Operations Runbook

## Health & Readiness Checks

- **Liveness (`GET /health`):** Confirms the Uvicorn process is responsive. Never depends on ChromaDB.
- **Readiness (`GET /ready`):** Verifies ChromaDB is reachable and returns `indexed_documents`. Returns HTTP `503` with a sanitized message if storage fails.
- **Metrics (`GET /metrics`):** Exposes Prometheus metrics:
  - `medical_rag_http_requests_total{method,path,status_code}`
  - `medical_rag_http_request_duration_seconds{method,path}`
  - `medical_rag_retrieval_duration_seconds{strategy}`
  - `medical_rag_agent_evaluations_total{outcome}` (`verified`, `abstained`, `safety_halt`, `error`)
  - `medical_rag_ingestion_chunks_total`

## Logging & Correlation

- Configure `LOG_FORMAT=json` (default in Dockerfile) for single-line JSON logs compatible with Loki / CloudWatch / Datadog.
- Every HTTP request sets `X-Request-ID` (propagated into every log line via `contextvars.ContextVar`). When investigating a `500` or `503`, grep logs by the returned `X-Request-ID`.

## Common Failure Modes & Recovery

### 1. `IncompatibleEmbeddingSpaceError` on Startup
**Cause:** `EMBEDDING_MODEL` or `MOCK_EMBEDDINGS` changed against an existing persisted ChromaDB collection, or legacy collection lacks `embedding_model` metadata.
**Resolution:** Either revert the embedding config to match the persisted index, or explicitly rebuild:
```bash
python -m app.main --setup-db --reseed
```

### 2. BM25 Stale Results After External DB Writes
In-API ingestion (`POST /documents/ingest`) and `VectorStoreManager` writes automatically bump `generation` and rebuild BM25 on the next lexical/hybrid query. If an external process modifies `vector_db/` directly, restart the API process or call `retriever.invalidate_cache()`.

### 3. Vector Store Backup & Recovery
Stop the API (or flush writes), archive the `vector_db/` directory (or Docker named volume `medical_vector_data`):
```bash
docker run --rm -v medical_vector_data:/data:ro -v "$(pwd)":/backup alpine \
  tar czf /backup/vector_db_backup.tar.gz -C /data .
```

### 4. Cloud LLM Failures
When `MOCK_LLM=false` and `OPENAI_API_KEY` is set, transient errors (timeouts, 429, 5xx) retry up to `LLM_MAX_RETRIES` times with exponential backoff + jitter; non-retryable 4xx errors fail immediately without retrying. On failure, `MedicalGenerator` logs the exception class (never the API key) and falls back to deterministic extraction.
