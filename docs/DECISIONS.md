# Architecture Decision Records (ADRs)

## ADR-001: Modular Monolith with FastAPI + LangGraph + Local ChromaDB
- **Decision:** Keep API, multi-agent workflow, hybrid retrieval, and vector store in a single deployable Python package.
- **Rationale:** The corpus is small and latency-sensitive; splitting into separate microservices would add serialization, auth, and deployment overhead without measurable benefit.
- **Trade-off:** Process-local state (`MemorySaver`, in-memory rate limiter) requires external backing (PostgreSQL / Redis) before scaling horizontally past one replica.

## ADR-002: Precomputed Inverted Index for Okapi BM25
- **Decision:** Replace per-query corpus re-tokenization in `BM25SearchIndex` with precomputed inverted posting lists, doc-length normalization coefficients, and top-K-only Pydantic model copying; invalidate via a monotonic `VectorStoreManager.generation` counter.
- **Rationale:** Eliminates O(N × tokens) work on every query while maintaining 100% score parity with the legacy implementation.
- **Trade-off:** Slightly higher index build time and RAM footprint (measured and reported in `benchmarks/reports/bm25_benchmark_report.json`).

## ADR-003: Strict Embedding Space Provenance Guard
- **Decision:** Store `embedding_model`, `embedding_mode`, and `embedding_dim` in ChromaDB collection metadata (including across `reset_collection()`) and raise `IncompatibleEmbeddingSpaceError` on mismatch.
- **Rationale:** Silently querying a neural index with CRC32 mock vectors (or vice versa) corrupts cosine similarity scores and breaks safety thresholds.
- **Alternative Considered:** Auto-wiping mismatched collections — rejected to prevent accidental data loss.

## ADR-004: Opt-In API Key Authentication & Safe Defaults
- **Decision:** Enforce `X-API-Key` / `Bearer` authentication via `hmac.compare_digest` whenever `API_KEY` is set; leave empty for frictionless local development and test compatibility.
- **Trade-off:** Deployers must remember to configure `API_KEY` for internet-facing deployments. Documented in `.env.example`, `docs/SECURITY.md`, and `docs/DEPLOYMENT.md`.

## ADR-005: Separate Liveness (`/health`) from Readiness (`/ready`)
- **Decision:** Keep `/health` strictly dependency-free; have `/ready` verify ChromaDB accessibility and return sanitized `503` on failure.
- **Rationale:** Prevents orchestrators from killing healthy processes during transient storage hiccups while keeping failing instances out of traffic rotation.

## ADR-006: Privacy-Safe Prometheus Metrics
- **Decision:** Instrument `/metrics` using low-cardinality labels (`method`, normalized `path`, `status_code`, `strategy`, `outcome`) with zero patient IDs, prompts, or document text.
- **Rationale:** Supports operational monitoring without introducing PHI leakage into telemetry systems.
