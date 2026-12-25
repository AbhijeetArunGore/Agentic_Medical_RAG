# API Reference

Base URL (local): `http://127.0.0.1:8000`
Interactive OpenAPI docs: `/docs` | ReDoc: `/redoc`

When `API_KEY` is configured in the environment, all endpoints except `/`, `/health`, `/ready`, `/docs`, `/openapi.json`, and `/redoc` require either:
- `X-API-Key: <your-api-key>`
- `Authorization: Bearer <your-api-key>`

All responses include:
- `X-Request-ID` (echoed from request or generated UUIDv4)
- `X-Response-Time-MS`
- Security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Cache-Control`, `Permissions-Policy`)

---

## Endpoints

| Method | Path | Role | Description |
|---|---|---|---|
| `GET` | `/` (and `/api/v1/`) | Exempt | Service metadata, version (`1.2.0`), supported languages (`en`/`hi`/`mr`) |
| `GET` | `/health` | Exempt | Liveness probe (`200 OK`) |
| `GET` | `/ready` | Exempt | Readiness probe verifying ChromaDB accessibility (`200` / `503`) |
| `POST` | `/query` | Any auth | Single-turn hybrid RAG retrieval + localized disclaimer |
| `POST` | `/evaluate-patient` | Any auth | Full 4-agent LangGraph CDS workflow, optional `conversation_id` follow-up, `language` (`en`/`hi`/`mr`), emergency notice |
| `POST` | `/documents/ingest` | `user`/`admin` | Ingest raw clinical text scoped to caller's `tenant_id` |
| `POST` | `/documents/upload` | `user`/`admin` | Multipart upload for PDF (with OCR fallback), TXT, MD, JSON |
| `GET` | `/documents` | Any auth | Paginated listing (`offset`, `limit`), scoped by caller's `tenant_id` |
| `DELETE` | `/documents/{document_id}` | Owner/`admin` | Safe deletion of chunks + metadata + BM25 invalidation |
| `POST` | `/conversations` | `user`/`admin` | Create persistent SQLite conversation |
| `GET` | `/conversations` | Any auth | List caller tenant's conversations |
| `GET` | `/conversations/{id}` | Owner/`admin` | Read conversation + message history |
| `DELETE` | `/conversations/{id}` | Owner/`admin` | Delete conversation + cascaded messages |
| `POST` | `/feedback` | Any auth | Record thumbs `up`/`down` feedback |
| `GET` | `/audit` | `admin` | List privacy-safe operational audit events |
| `GET` | `/diagnostics` | Any auth | Non-sensitive runtime configuration summary |
| `GET` | `/metrics` | Any auth | Prometheus exposition format metrics (if `ENABLE_METRICS=true`) |

All routes above are also available under `/api/v1/*`.

---

## Example Requests

### `POST /query`
```bash
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": "PAT-2026-X88",
    "query": "What is the recommended pharmacotherapy for Type 2 Diabetes with rising creatinine?"
  }'
```

### `POST /evaluate-patient`
```bash
curl -X POST "http://127.0.0.1:8000/evaluate-patient" \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": "PAT-2026-S02",
    "patient_history": "History of bilateral renal artery stenosis. Creatinine 1.8 mg/dL.",
    "query": "Can ACE inhibitors be prescribed safely?"
  }'
```

### `POST /documents/ingest`
```bash
curl -X POST "http://127.0.0.1:8000/documents/ingest" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "KDIGO Addendum: Monitor serum potassium within 4 weeks of starting MRA therapy.",
    "source_name": "KDIGO Addendum",
    "document_id": "kdigo_addendum_1"
  }'
```

### Error Status Codes

| Code | Meaning |
|---|---|
| `400` | Invalid `Content-Length` or document ingestion validation error |
| `401` | Missing or invalid API key (when `API_KEY` is configured) |
| `413` | Request body exceeds `MAX_REQUEST_BODY_BYTES` |
| `422` | Pydantic schema validation error (e.g., invalid `patient_id` or empty query) |
| `429` | Rate limit exceeded (`Retry-After` header included) |
| `500` | Sanitized internal error (correlate via `X-Request-ID` in server logs) |
| `503` | Vector store dependency unavailable on `/ready` |
