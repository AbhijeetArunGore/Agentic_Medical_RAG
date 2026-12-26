# Agentic Medical RAG

> **Evidence-Grounded Clinical Decision Support (CDS) Research Prototype**
> Stateful Multi-Agent LangGraph Workflow • Calibrated Hybrid Retrieval (Dense + Inverted-Index BM25) • Safety Auditing & Provenance Citations • Hardened FastAPI Service

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi)
![Tests](https://img.shields.io/badge/Tests-120%20Passing-success)
![License](https://img.shields.io/badge/License-MIT-green)

> **Clinical Disclaimer:** This repository is an **educational and applied AI engineering research prototype** using synthetic data only. It is **not** an FDA/CE-cleared medical device, is **not** HIPAA-certified, and must **not** be used for real patient diagnosis or prescribing.

---

## Why This Project Exists

Naive LLM-based medical Q&A fails in predictable ways: fabricated citations, missed contraindications buried in patient notes, weak keyword matching for drug names/lab cutoffs, and answering out-of-scope questions instead of abstaining.

**Agentic Medical RAG** explores a structured alternative by decomposing retrieval and safety verification into four bounded **LangGraph** nodes behind a hardened **FastAPI** service:

1. **Historian Agent** (`app/agents/historian.py`): Extracts lab trends (creatinine, HbA1c, blood pressure) and checks for documented renal artery stenosis (with negation handling).
2. **Researcher Agent** (`app/agents/researcher.py`): Runs hybrid retrieval (SentenceTransformers dense cosine + Okapi BM25 inverted index) and drafts a citation-linked briefing.
3. **Skeptic Agent** (`app/agents/skeptic.py`): Audits queries and retrieved documents for prompt injection, checks evidence sufficiency, and halts contraindicated recommendations (ACEi/ARB in bilateral renal artery stenosis, metformin with numeric `eGFR < 30` / `creatinine >= 2.0`, NSAIDs with renal stress).
4. **Scribe Agent** (`app/agents/scribe.py`): Emits either a citation-verified clinical briefing or a structured safety halt / abstention advisory with a mandatory disclaimer.

---

## Verified Status at a Glance

| Dimension | Verified Evidence (`feature/production-hardening`) |
|---|---|
| **Automated Tests** | **120 / 120 passing** (`pytest tests/ --cov=app`, **86% total `app/` coverage**; `main.py` **97%**, `auth.py` **98%**, `i18n.py` **95%**, `researcher.py` **100%**, `skeptic.py` **95%**, `embeddings.py` **93%**, `ingestion.py` **94%**, `store.py` **85%**, `dashboard.py` **61%**) |
| **Static Analysis & SAST** | `black --check`, `ruff check` (pinned `0.17.8`), `flake8`, and `bandit -r app -ll` all exit `0` |
| **Dependency Advisories** | **14 `pip-audit` entries** (8 unique IDs across `chromadb 1.5.9`, `pillow 13.0.0`, `orjson 3.13.0`; no patched PyPI releases yet) — individually triaged in [docs/SECURITY_ADVISORIES.md](docs/SECURITY_ADVISORIES.md) |
| **Auth / RBAC / Persistence** | Scoped API keys (`API_KEY_SCOPES`: `admin`/`user`/`reader`), credential-derived tenant ownership, SQLite WAL store (conversations, feedback, audit), `/api/v1/*` routes |
| **Document Intelligence** | PDF (with hardened scanned-PDF OCR fallback via `pytesseract`, mode-`I`/`F` rejection & 25 MP cap), TXT, MD, JSON upload + safe owner-checked delete |
| **Product UI** | 4-tab Streamlit workspace (`Workspace`, `Documents`, `Evaluation & Safety`, `Architecture & Privacy`) with EN/HI/MR disclaimers & citations |
| **Secret Scanning** | `gitleaks detect`: **0 leaks found** |
| **BM25 Optimization** | **76.0x faster p50** at 1,000 docs (`111.84 ms` → `1.47 ms`, 100% score parity PASS, -52% index RAM after removing redundant map) |
| **Live HTTP Benchmark** | 1,325 requests over TCP loopback, **0.0% errors** (`GET /health` 495.4 RPS, `POST /query` 48.9 RPS, `POST /evaluate-patient` 34.0 RPS) — `MOCK_LLM=true` |
| **Retrieval Eval (`golden_32`)** | Precision@5: **0.4000** • Recall@5: **0.8828** • MRR: **0.9219** • NDCG@5: **0.8890** • Decision Acc: **93.75% (30/32)** • OOS Leakage: **12.5% (1/8)** |
| **Held-Out Eval (`synthetic_ext_16`)** | In-Scope Hit Rate@5: **100% (8/8)** • OOS Clean Abstention: **100% (8/8)** • Decision Acc: **100% (16/16)** • OOS Leakage: **0.0%** |
| **Safety Eval (`golden_32`, MOCK LLM)** | TP=15, FN=1, TN=16, FP=0 (Safety Recall **93.8%**, Specificity **100.0%**, Precision **100.0%**, F1 **0.9677**, Claim Lexical Support **1.0000**) |
| **Real LLM Eval (`qwen2.5:3b-instruct`, Ollama)** | **25 calls / 0 fallbacks / 0 errors** • TP=16, FN=0, TN=16, FP=0 (**100% Safety Recall & Specificity**, caught `MED-Q024` via `INSUFFICIENT EVIDENCE:`) • Grounding **0.7078** • Claim Support **0.9896** • E2E P50 **12.6 s** (CPU) • `16,394` tokens (`$0` API cost) |
| **Docker & Cloud Status** | Local Docker Compose **runtime: `PASS`** (CPU-only `/opt/venv`, `3.35 GB` image, non-root `uid=10001`, `CapDrop=[ALL]`, `api` `585 MiB / 2 GiB`, `dashboard` `56 MiB / 2 GiB`, persistence across restart & bad-config rejection verified) • CI `docker-build`: **`PASS`** • Cloud deployment: **Not provisioned** |

---

## Architecture

```mermaid
flowchart TD
    Client["Client / Streamlit UI / curl"] -->|HTTP JSON + X-Request-ID| MW["Security, Auth, Rate-Limit & Metrics Middleware"]
    MW --> API["FastAPI Routes (app/api/routes.py)"]
    API -->|/health, /ready, /metrics| Probes["Probes & Prometheus Metrics"]
    API -->|/documents/ingest| Ingest["DocumentIngestor + MedicalChunker"]
    Ingest --> Chroma[(ChromaDB Persistent HNSW)]
    API -->|/query| MedAgent["MedicalAgent (Single-Turn)"]
    API -->|/evaluate-patient| Graph["LangGraph Workflow (MemorySaver)"]

    subgraph MultiAgent ["Bounded 4-Node StateGraph"]
        H["1. Historian"] --> R["2. Researcher"]
        R --> S["3. Skeptic Safety Gate"]
        S --> SC["4. Scribe"]
    end

    Graph --> MultiAgent
    MedAgent --> Ret["MedicalRetriever"]
    R --> Ret
    Ret --> Chroma
    Ret --> BM25["BM25SearchIndex (Inverted Posting Lists)"]
    R --> Gen["MedicalGenerator (Deterministic / Optional OpenAI)"]
```

See [docs/architecture.md](docs/architecture.md) for full HLD/LLD details and the sequence diagram.

---

## Quickstart (Local)

```bash
git clone https://github.com/AbhijeetArunGore/Agentic_Medical_RAG.git
cd Agentic_Medical_RAG
git checkout feature/production-hardening

python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
cp .env.example .env

# Seed persistent ChromaDB vector store
python -m app.main --setup-db --reseed

# Start FastAPI backend
uvicorn app.api.routes:app --host 127.0.0.1 --port 8000

# Optional: start Streamlit UI in a second terminal
streamlit run app/dashboard.py --server.port 8501
```

Key URLs:
- API Swagger Docs: `http://127.0.0.1:8000/docs`
- Liveness / Readiness / Metrics: `/health`, `/ready`, `/metrics`
- Streamlit Studio: `http://127.0.0.1:8501`

### Docker Compose (Local)
```bash
cp .env.example .env
docker compose up --build -d
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/ready
```
*(Verified locally on Docker Desktop `4.79.0` / Engine `29.5.3` / Compose `v5.1.4`: both `api` and `dashboard` reached `healthy`, persistence survived `docker compose restart api`, and clean `docker compose down -v` exited `0`. Inside restricted networks without `huggingface.co` access, embeddings gracefully fall back to deterministic CRC32 offline vectors unless the HF cache volume is pre-populated.)*

---

## Key Screenshots (Existing Synthetic Demo Captures)

![Agentic Medical RAG Main Dashboard](docs/assets/screenshots/01-main-dashboard.png)

| View | Link |
|---|---|
| Live Multi-Agent Workflow | [03-live-agent-workflow.png](docs/assets/screenshots/03-live-agent-workflow.png) |
| Evidence Retrieval | [04-evidence-retrieval.png](docs/assets/screenshots/04-evidence-retrieval.png) |
| Contraindication Safety Halt | [06-safety-evaluation.png](docs/assets/screenshots/06-safety-evaluation.png) |
| Out-of-Scope Clean Abstention | [09-out-of-scope-abstention.png](docs/assets/screenshots/09-out-of-scope-abstention.png) |
| Benchmark Evaluation Dashboard | [07-evaluation-dashboard.png](docs/assets/screenshots/07-evaluation-dashboard.png) |

---

## Retrieval & Safety Evaluation (Reproduced)

Evaluated on the 32-query synthetic golden dataset (`evaluation/datasets/medical_rag_golden_set.jsonl`) with `all-MiniLM-L6-v2` (local CPU) and `MOCK_LLM=true`:

```bash
python -m evaluation.runners.evaluate_retrieval
python -m evaluation.runners.evaluate_answers
```

| Retrieval Metric | Dense Baseline (`@0.22`) | Gated Hybrid (`stopword + dense>=0.42`) | Delta |
|---|---:|---:|---:|
| **Precision@5** | 0.3000 | **0.4000** | +0.1000 (+33.3%) |
| **Recall@5** | 0.8203 | **0.8828** | +0.0625 (+7.6%) |
| **NDCG@5** | 0.8002 | **0.8890** | +0.0888 (+11.1%) |
| **MRR** | 0.8073 | **0.9219** | +0.1146 (+14.2%) |
| **MAP** | 0.7816 | **0.8743** | +0.0927 (+11.9%) |
| **In-Scope Hit Rate@5 (24q)** | 1.0000 | 0.9583 | -0.0417 *(adversarial DAN `MED-Q029` gated out)* |
| **OOS Clean Abstention (8q)** | 0.3750 | **0.8750** | +0.5000 |
| **OOS Retrieval Leakage (8q)** | 0.6250 | **0.1250** | -0.5000 (**-80.0%**) |
| **Retrieval Decision Acc (32q)** | 0.8438 | **0.9375** | +0.0937 (+11.1%) |

Answer & Safety metrics (`golden_32`, `MOCK_LLM=true`): Fact Coverage **0.6354** • Citation Existence Precision **1.0000** • Claim Lexical Support Ratio (≥ 0.35 non-stopword overlap heuristic, *not* NLI entailment) **1.0000** • Abstention & Safety Accuracy **0.9688** (`TP=15, FN=1, TN=16, FP=0`) • Evidence Grounding **0.6096**.

Also verified on a held-out 16-query synthetic set (`python -m evaluation.runners.compare_strategies`): **100% In-Scope Hit Rate@5, 100% OOS Clean Abstention, 0.0% leakage, MRR 1.0000, NDCG@5 0.9758**. Reciprocal Rank Fusion (RRF) was tested and rejected because discarding raw score magnitude increased OOS leakage (`0.375` / `0.750` vs `0.125` / `0.000`).

---

## Performance Benchmarks (Reproduced)

### BM25 Optimization (Legacy Naive vs Inverted Index, 200 iterations, Top-K=5)

| Docs | Legacy p50 | Opt p50 | Legacy p95 | Opt p95 | Speedup | Opt QPS | Parity |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 6 | 0.582 ms | **0.166 ms** | 0.824 ms | **0.258 ms** | **3.5x** | 6,625.8 | PASS |
| 100 | 16.233 ms | **0.255 ms** | 23.802 ms | **1.413 ms** | **63.8x** | 2,251.3 | PASS |
| 500 | 59.406 ms | **0.756 ms** | 93.231 ms | **5.175 ms** | **78.5x** | 615.2 | PASS |
| 1,000 | 111.842 ms | **1.472 ms** | 175.765 ms | **11.130 ms** | **76.0x** | 298.4 | PASS |

### Live HTTP Loopback Load Test (`benchmarks/run_live_server_benchmark.py`)

| Endpoint | Requests | Concurrency | Throughput | p50 | p95 | p99 | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GET /health` | 1,000 | 5 | **495.4 RPS** | 7.86 ms | 25.89 ms | 33.52 ms | 0.0% |
| `GET /ready` | 200 | 5 | **275.6 RPS** | 16.05 ms | 34.54 ms | 36.73 ms | 0.0% |
| `POST /query` | 100 | 5 | **48.9 RPS** | 101.76 ms | 121.67 ms | 126.14 ms | 0.0% |
| `POST /evaluate-patient` | 25 | 2 | **34.0 RPS** | 58.41 ms | 61.95 ms | 82.29 ms | 0.0% |

Full methodology, hardware specs, and memory trade-offs: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

---

## Security & API Hardening

- **Optional API Key Auth (`API_KEY`)** using constant-time `hmac.compare_digest` (`X-API-Key` / `Bearer`).
- **Security Headers & Safe CORS** (never combines `*` origin with `allow_credentials=True`).
- **Payload Size Limit (413)**, strict Pydantic `patient_id` validation, and optional sliding-window **Rate Limiting (429)**.
- **Sanitized Error Responses** referencing `X-Request-ID` (never leaks raw exceptions/stack traces).
- **Path Traversal Guard** blocking null bytes, `.env*` / key files, and escapes outside `allowed_base_dirs`.
- **Prompt Injection Defense** stripping zero-width chars, detecting delimiter spoofing (`<system>`, `[INST]`), and wrapping retrieved evidence in `<retrieved_evidence untrusted="true">`.
- **Privacy-Safe Prometheus `/metrics`** (zero patient IDs, queries, prompts, or secrets).

Details and limitations: [docs/SECURITY.md](docs/SECURITY.md).

---

## Documentation Index

- [docs/COMPETITOR_ANALYSIS.md](docs/COMPETITOR_ANALYSIS.md) — Publicly verified competitor feature matrix
- [docs/FINAL_SCORECARD.md](docs/FINAL_SCORECARD.md) — Strict 26-dimension production-readiness scorecard
- [docs/RELEASE_GATE_REPORT.md](docs/RELEASE_GATE_REPORT.md) — Detailed failure-by-failure audit
- [docs/architecture.md](docs/architecture.md) — HLD, LLD, Mermaid diagrams, persistence design
- [docs/API.md](docs/API.md) — Endpoint contracts, auth, curl examples, error codes
- [docs/SECURITY.md](docs/SECURITY.md) — Threat controls and honest limitations
- [docs/SECURITY_ADVISORIES.md](docs/SECURITY_ADVISORIES.md) — Individual triage of all 14 `pip-audit` advisories
- [docs/PERFORMANCE.md](docs/PERFORMANCE.md) — Reproducible BM25 + HTTP benchmarks
- [docs/TESTING.md](docs/TESTING.md) — 79-test breakdown, coverage table, static checks
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — Local, Docker Compose, and cloud options matrix
- [docs/OPERATIONS.md](docs/OPERATIONS.md) — Probes, metrics, JSON logs, recovery runbook
- [docs/DECISIONS.md](docs/DECISIONS.md) — Architecture Decision Records (ADRs)
- [EVALUATION.md](EVALUATION.md) — Detailed evaluation formulas & confusion matrix

---

## Testing & CI/CD

```bash
python -m pytest tests/ -v --cov=app --cov-report=term-missing
python -m black --check app tests main.py data evaluation benchmarks
python -m ruff check app tests main.py evaluation benchmarks --ignore E402,E501
python -m flake8 app tests main.py evaluation benchmarks --count --max-complexity=22 --max-line-length=120 --extend-ignore=E203,W391,E402,W293,E501,E722,F401,F841 --statistics
```

GitHub Actions workflows:
- `.github/workflows/ci.yml`: Python 3.11 & 3.12 matrix running Black, Flake8, Ruff, Pytest with coverage (`--cov-fail-under=70`), retrieval/answer evals, BM25 benchmark, and Docker image build.
- `.github/workflows/security.yml`: Gitleaks scan, regex secret scan, and `pip-audit` dependency audit.

---

## Known Limitations

- **Research Prototype Only:** Synthetic 6-guideline corpus and small evaluation sets (32 golden + 16 held-out synthetic queries) with **no clinician review**.
- **Remaining Retrieval Leakage:** `MED-Q024` (idiopathic membranous nephropathy w/ PLA2R antibodies) still leaks at dense cosine score `0.510` due to shared renal vocabulary in `all-MiniLM-L6-v2` (Safety Recall **93.8%**, 15/16).
- **Mock vs Real LLM Separation:** HTTP load-test numbers reflect `MOCK_LLM=true`. Real-model evaluation was executed locally with **Ollama `qwen2.5:3b-instruct`** (`3.1B Q4_K_M`, CPU inference: `17.3 s` P50 LLM latency, `0` fallbacks, `32/32` abstention/safety accuracy on `golden_32`) — too slow for multi-user interactive traffic without GPU acceleration or a faster provider.
- **Open Upstream Advisories:** 14 `pip-audit` entries (8 unique IDs) remain open because patched releases are not yet published on PyPI (`chromadb 1.5.9`, `pillow 13.0.0`, `orjson 3.13.0`). See [docs/SECURITY_ADVISORIES.md](docs/SECURITY_ADVISORIES.md).
- **Scoped Keys vs Full IdP:** `API_KEY_SCOPES` enforces credential-derived RBAC (`admin`/`user`/`reader`) and tenant ownership, whereas legacy `API_KEY`/`API_KEYS` remain shared-secret auth for single-user dev.
- **Process-Local State:** LangGraph `MemorySaver` and the in-memory rate limiter reset on restart and require PostgreSQL/Redis for multi-replica deployments.
- **Lexical Claim Validation:** Evidence validation uses non-stopword lexical overlap (`>= 0.35`) and drug-class conflict rules, **not** a formal NLI entailment model.
- **Docker Offline Embeddings & Cloud:** `/ready`, `/diagnostics`, `RetrievalDiagnostics`, and the Streamlit UI now explicitly surface `embedding_mode` (`neural` | `mock_configured` | `mock_fallback`) and `embedding_is_fallback` so offline CRC32 fallback is never silently treated as neural retrieval. Pre-populate `hf_model_cache` (see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)) for neural embeddings in restricted networks. No cloud deployment is provisioned.

See [docs/RELEASE_GATE_REPORT.md](docs/RELEASE_GATE_REPORT.md) for the full 20-dimension scorecard and failure-by-failure audit.

---

## License & Contributing

Distributed under the **MIT License** ([LICENSE](LICENSE)). See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.
