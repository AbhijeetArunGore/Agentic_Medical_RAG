# Agentic Medical RAG

> **Evidence-Grounded Clinical Decision Support (CDS) Research Prototype**
> Stateful Multi-Agent LangGraph Workflow • Calibrated Hybrid Retrieval (Dense + Inverted-Index BM25) • Safety Auditing & Provenance Citations • Hardened FastAPI Service

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi)
![Tests](https://img.shields.io/badge/Tests-79%20Passing-success)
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
| **Automated Tests** | **79 / 79 passing** (`pytest tests/ -v --cov=app`, 71% total `app/` coverage; **86%–100%** across core backend/agent/retrieval modules) |
| **Static Analysis** | `black --check`, `flake8`, and `ruff check` all exit `0` |
| **Secret Scanning** | `gitleaks detect` across 67 commits / 439 KB: **0 leaks found** |
| **BM25 Optimization** | **76.0x faster p50** at 1,000 docs (`111.84 ms` → `1.47 ms`, 100% score parity PASS) |
| **Live HTTP Benchmark** | 1,325 requests over TCP loopback, **0.0% errors** (`GET /health` 495.4 RPS, `POST /query` 48.9 RPS, `POST /evaluate-patient` 34.0 RPS) |
| **Retrieval Eval (32q)** | In-Scope Hit Rate@5: **100% (24/24)** • MRR: **0.8229** • Retrieval Decision Acc: **84.38% (27/32)** • OOS Leakage: **62.5% (5/8)** |
| **Safety Eval (32q)** | TP=10, FN=6, TN=15, FP=1 (Safety Recall **62.5%**, Specificity **93.8%**, Precision **90.9%**, F1 **0.7407**) |
| **Cloud Deployment** | **Not deployed** (local verification only; Docker daemon was offline locally during this run — CI includes `docker-build`) |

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
*(Docker image build is defined in `Dockerfile` and CI `docker-build`, but could not be executed locally here because the Docker daemon was stopped.)*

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

| Retrieval Metric | Dense Baseline | Hybrid (0.6 Dense + 0.4 BM25) | Delta |
|---|---:|---:|---:|
| **Precision@5** | 0.3000 | **0.3062** | +0.0062 (+2.07%) |
| **Recall@5** | 0.8203 | **0.8359** | +0.0156 (+1.90%) |
| **MRR** | 0.8073 | **0.8229** | +0.0156 (+1.93%) |
| **MAP** | 0.7816 | **0.8012** | +0.0196 (+2.51%) |
| **In-Scope Hit Rate@5 (24q)** | 1.0000 | **1.0000** | 0.0000 |
| **OOS Clean Abstention (8q)** | 0.3750 | **0.3750** | 0.0000 |
| **OOS Retrieval Leakage (8q)** | 0.6250 | **0.6250** | 0.0000 |
| **Retrieval Decision Acc (32q)** | 0.8438 | **0.8438** | 0.0000 |

Answer & Safety metrics (32q): Fact Coverage **0.5313** • Citation Existence Precision **1.0000** • Claim Lexical Support Ratio (≥ 0.35 non-stopword overlap heuristic, *not* NLI entailment) **0.7500** • Abstention & Safety Accuracy **0.7812** • Evidence Grounding **0.5769**.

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

- [docs/architecture.md](docs/architecture.md) — HLD, LLD, Mermaid diagrams, persistence design
- [docs/API.md](docs/API.md) — Endpoint contracts, auth, curl examples, error codes
- [docs/SECURITY.md](docs/SECURITY.md) — Threat controls and honest limitations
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

## Current Limitations & Roadmap

- Small synthetic corpus (6 cardiorenal guidelines, 32-query golden set); out-of-scope leakage is 62.5% with general-purpose `all-MiniLM-L6-v2` embeddings.
- Safety recall is 62.5% (6/16 unsafe cases not halted in the golden set).
- Claim support uses a lexical overlap heuristic (≥ 35%), not a formal NLI model.
- `MemorySaver` and in-memory rate limiter are process-local (PostgreSQL/Redis needed for multi-replica scaling).
- Next priorities: cross-encoder reranking, domain-specific biomedical embeddings, PostgreSQL checkpointing + audit log, RBAC/JWT auth, and live cloud deployment with verified Docker CI.

---

## License & Contributing

Distributed under the **MIT License** ([LICENSE](LICENSE)). See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.
