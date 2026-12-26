# Deployment Guide

> **Deployment Status:** **Verified locally via Docker Compose (`PASS`); NOT deployed to a cloud environment.** All runtime verification was performed on Docker Desktop `4.79.0` (Engine `29.5.3`, Compose `v5.1.4`, `linux/amd64`) and Python `3.12.6` (Windows 11). CI `docker-build` also passes on Ubuntu Linux.

---

## 1. Local Python Deployment

```bash
git clone https://github.com/AbhijeetArunGore/Agentic_Medical_RAG.git
cd Agentic_Medical_RAG
git checkout feature/production-hardening

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
cp .env.example .env

# Seed ChromaDB vector store (use --reseed only when changing embedding models)
python -m app.main --setup-db --reseed

# Start FastAPI backend
uvicorn app.api.routes:app --host 127.0.0.1 --port 8000

# Optional: start Streamlit UI in a second terminal
streamlit run app/dashboard.py --server.port 8501
```

Verify:
- `curl http://127.0.0.1:8000/health`
- `curl http://127.0.0.1:8000/ready`
- `curl http://127.0.0.1:8000/metrics`

---

## 2. Local Docker Compose Deployment

Requires Docker Engine + Docker Compose v2.

```bash
cp .env.example .env
# Optional: set API_KEY in .env to require auth on API endpoints

docker compose up --build -d
docker compose ps
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/ready
```

Tear down while keeping persisted vector store volume:
```bash
docker compose down
```

Note: `docker-compose.yml` binds ports to `127.0.0.1` by default, sets `no-new-privileges:true`, `cap_drop: [ALL]`, memory/CPU limits (`2g` / `2.0` CPUs for API), persistent `medical_vector_data` and `hf_model_cache` volumes, and JSON structured logging.

### Verified Local Docker Compose Runtime Evidence (2026-12-26)

| Check | Result | Measured Evidence |
|---|---|---|
| **CPU-only `/opt/venv` Build** | `PASS` | `3.35 GB` per image (eliminated 3+ GB unused NVIDIA CUDA wheels) |
| **Hardening & Non-Root** | `PASS` | `uid=10001(appuser)`, `CapDrop=[ALL]`, `no-new-privileges:true`, `Restart=unless-stopped` |
| **Probes & UI** | `PASS` | `GET /health` `200` (`2.18 ms`, security headers), `GET /ready` `200` (`8.65 s` cold start), `GET /metrics` `200`, Streamlit `/_stcore/health` `200`, `/` `200` |
| **Memory Usage** | `PASS` | `api`: **`585.1 MiB / 2 GiB (28.57%)`** • `dashboard`: **`56.25 MiB / 2 GiB (2.75%)`** |
| **Ingestion & Persistence** | `PASS` | `POST /documents/ingest` (`200`, 1 chunk) → `docker compose restart api` → `GET /ready` (`indexed_documents=1`, `smoke_persisted=True`) → `DELETE /api/v1/documents/{id}` (`200`) |
| **Negative Config Validation** | `PASS` | `CHUNK_SIZE=100 CHUNK_OVERLAP=200` exited `1` with Pydantic `ValidationError` |
| **Logs & Graceful Shutdown** | `PASS` | Structured JSON logs with `request_id` (zero secrets/raw queries); `docker compose down -v` exited `0` |
| **Air-Gapped Embeddings Note** | `INFO` | Container fell back cleanly to deterministic CRC32 embeddings when `huggingface.co` was unreachable; pre-populate the `hf_model_cache` volume for neural embeddings in restricted networks. |

---

## 3. Cloud Hosting Assessment (Not Provisioned)

| Option | Persistent Storage | CPU/RAM Fit | Cold Starts | Verdict |
|---|---|---|---|---|
| **AWS ECS Fargate + EFS** | Yes (EFS for ChromaDB) | 2 vCPU / 4 GB fits SentenceTransformers CPU | Low with min task=1 | Strongest AWS production path for API + Streamlit |
| **AWS EC2 (t3.medium/large)** | EBS volume | Simple single-host Docker Compose | None | Lowest ops overhead for demos |
| **Render / Railway** | Persistent disk add-on | 2–4 GB RAM required if loading PyTorch/MiniLM | Moderate | Easiest PaaS demo hosting (use `MOCK_EMBEDDINGS=true` for 512 MB tiers) |
| **Hugging Face Spaces (Docker)** | Limited ephemeral unless persistent storage enabled | Good for Streamlit UI demo | Moderate | Best free portfolio demo if using `MOCK_EMBEDDINGS=true` or small CPU tier |

**Hardware note:** GPU is **not** required for `all-MiniLM-L6-v2` (384-dim) or deterministic mock mode. If adding local LLM inference (Ollama), provision at least 8–16 GB RAM (or GPU for low-latency generation).
