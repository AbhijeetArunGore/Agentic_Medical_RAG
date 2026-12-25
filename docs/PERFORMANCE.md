# Performance Benchmarks & Methodology

All numbers in this document were measured directly on this branch (`feature/production-hardening`). No external cloud LLM latency is included (`MOCK_LLM=true` deterministic synthesis).

## Environment
- **Platform:** Windows 11 (`10.0.26300-SP0`)
- **CPU:** `Intel64 Family 6 Model 140 Stepping 2, GenuineIntel`
- **Python:** `3.12.6`
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim, local CPU) for HTTP benchmark; pure-Python tokenization for BM25 benchmark.

---

## 1. BM25 Optimization: Legacy Naive vs Optimized Inverted Index

**Reproduce:**
```bash
python benchmarks/run_bm25_benchmark.py --sizes 6 100 500 1000 --iterations 200 --warmup 20
```
**Report:** `benchmarks/reports/bm25_benchmark_report.json`

### Changes Made
1. Replaced per-query re-tokenization and `tf_map` rebuilding with precomputed inverted posting lists (`term -> list[(doc_idx, tf)]`).
2. Precomputed per-document BM25 denominator normalization coefficients (`_doc_len_norm`).
3. Sorted `(doc_idx, chunk_id, score)` tuples and copied Pydantic `RetrievedChunk` models only for the final `top_k` results (eliminated chunk mutation race conditions).
4. Removed unused `doc_tf_maps` dictionary after profiling showed redundant memory usage (cut 1,000-doc index peak memory by **52%**, from 8,513 KB to 4,086 KB).

### Results (200 iterations, 20 warm-up, Top-K=5, 8 queries)

| Corpus Size (docs) | Legacy p50 | Opt p50 | Legacy p95 | Opt p95 | p50 Speedup | Opt QPS | Legacy Build Peak RAM | Opt Build Peak RAM | Score Parity |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 6 | 0.582 ms | **0.166 ms** | 0.824 ms | **0.258 ms** | **3.5x** | 6,625.8 | 17.96 KB | 27.97 KB | PASS |
| 100 | 16.233 ms | **0.255 ms** | 23.802 ms | **1.413 ms** | **63.8x** | 2,251.3 | 36.01 KB | 428.83 KB | PASS |
| 500 | 59.406 ms | **0.756 ms** | 93.231 ms | **5.175 ms** | **78.5x** | 615.2 | 79.30 KB | 1,978.60 KB | PASS |
| 1,000 | 111.842 ms | **1.472 ms** | 175.765 ms | **11.130 ms** | **76.0x** | 298.4 | 143.55 KB | 4,086.44 KB | PASS |

**Trade-off Note:** Precomputed posting lists trade ~4 MB RAM at 1,000 chunks (and slightly higher one-time build time: 249 ms vs 192 ms) for **76x faster p50 query latency**.

---

## 2. Live HTTP Server Load Benchmark (TCP Loopback)

**Reproduce:**
```bash
python benchmarks/run_live_server_benchmark.py
```
**Report:** `benchmarks/reports/http_benchmark_report.json`

Measured against an ephemeral Uvicorn ASGI server (`127.0.0.1:8765`, single worker, `MOCK_LLM=true`, neural `all-MiniLM-L6-v2` embeddings, security/rate-limit/Prometheus middleware enabled, `X-Request-ID` structured logging):

| Endpoint | Requests | Concurrency | Warm-up | Throughput | Mean | p50 | p95 | p99 | Error Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GET /health` | 1,000 | 5 | 50 | **495.4 RPS** | 9.89 ms | **7.86 ms** | 25.89 ms | 33.52 ms | 0.0% |
| `GET /ready` | 200 | 5 | 10 | **275.6 RPS** | 17.69 ms | **16.05 ms** | 34.54 ms | 36.73 ms | 0.0% |
| `POST /query` (Hybrid RAG) | 100 | 5 | 10 | **48.9 RPS** | 101.22 ms | **101.76 ms** | 121.67 ms | 126.14 ms | 0.0% |
| `POST /evaluate-patient` (4-Agent Graph) | 25 | 2 | 2 | **34.0 RPS** | 58.61 ms | **58.41 ms** | 61.95 ms | 82.29 ms | 0.0% |

### Engineering Interpretation
- **`POST /query` (concurrency=5) vs `POST /evaluate-patient` (concurrency=2):** Higher concurrency on single-worker CPU `SentenceTransformer.encode()` increases thread contention (~101 ms p50 at 5 workers vs ~58 ms p50 at 2 workers). Under real cloud LLM APIs (OpenAI, Anthropic, hosted Ollama), generation latency (typically 500–2,000+ ms) would dominate end-to-end latency.
- **Note vs historical `BENCHMARKS.md`:** Earlier numbers were recorded before adding security/metrics middleware, request-ID context logging, and under a different runtime load profile. Always compare before/after on identical hardware and configuration.
