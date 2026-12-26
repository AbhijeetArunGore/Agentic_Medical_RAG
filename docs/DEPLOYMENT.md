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
| **Air-Gapped Embeddings Note** | `INFO` | Container fell back cleanly to deterministic CRC32 embeddings (`embedding_mode="mock_fallback"`, `embedding_is_fallback=true`) when `huggingface.co` was unreachable. Pre-populate `hf_model_cache` for neural embeddings. |

### Pre-Populating Hugging Face Model Cache (Restricted / Air-Gapped Networks)

Because `MedicalEmbeddingFunction` loads with `local_files_only=True` to avoid hanging network calls during offline startup, containers without pre-cached weights fall back to `mock-crc32-384d` (surfaced transparently on `/ready`, `/diagnostics`, and the Streamlit warning banner).

To run **neural `all-MiniLM-L6-v2` embeddings** inside Docker:

```bash
# Option A: Populate the named volume once from a machine with HuggingFace access
docker run --rm -v agentic_medical_rag_hf_model_cache:/cache \
  -e HF_HOME=/cache python:3.11-slim \
  bash -c "pip install -q huggingface_hub && python -c \"from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2')\""

# Option B: Bind-mount an already-populated host HuggingFace cache read-only in docker-compose.yml:
#   - ${USERPROFILE:-$HOME}/.cache/huggingface:/home/appuser/.cache/huggingface:ro
```

Verify active mode after startup:
```bash
curl -fsS http://127.0.0.1:8000/ready
# Expected when neural cache is present:
# {"ready":true,...,"embedding_mode":"neural","embedding_model":"sentence-transformers/all-MiniLM-L6-v2","embedding_is_fallback":false}
```

---

## 3. Cloud Deployment Blueprint (NOT Provisioned)

```mermaid
flowchart LR
    User["HTTPS Client"] -->|TLS 1.3| Proxy["Reverse Proxy (Caddy / ALB)"]
    Proxy -->|/api/*| API["FastAPI Container (UID 10001, 2 vCPU / 2-4 GB)"]
    Proxy -->|/| UI["Streamlit Container (UID 10001, 1 vCPU / 2 GB)"]
    API --> Vol[("Persistent Disk / EFS\nChromaDB + SQLite WAL")]
    UI --> Vol
    API -.->|Optional HTTPS + Secret| LLM["Managed LLM API / Private Ollama GPU"]
    API -.->|Scrape /metrics| Mon["Prometheus + Grafana + Log Aggregator"]
```

### Reverse Proxy / HTTPS Snippet (`Caddyfile`, Example)
```caddy
rag-staging.example.com {
    handle_path /api/* {
        reverse_proxy 127.0.0.1:8000
    }
    handle {
        reverse_proxy 127.0.0.1:8501
    }
    header {
        Strict-Transport-Security "max-age=31536000; includeSubDomains"
        X-Content-Type-Options "nosniff"
        X-Frame-Options "DENY"
    }
}
```

### Secret Management, Backup & Rollback

- **Secrets:** Never bake `.env` or keys into images. Inject `API_KEY_SCOPES`, `OPENAI_API_KEY`, and `CORS_ORIGINS` via AWS Secrets Manager / SSM Parameter Store, Fly/Render Secret Env, or Docker Secrets. Never expose an unauthenticated instance publicly.
- **Backup (`medical_vector_data` volume):**
  ```bash
  docker run --rm -v agentic_medical_rag_medical_vector_data:/data -v "$(pwd)":/backup alpine \
    tar czf /backup/vector_db_backup_$(date +%Y%m%d).tar.gz -C /data .
  ```
- **Restore:** Stop services (`docker compose down`), extract tarball into the volume, restart (`docker compose up -d`), and verify `GET /ready` `indexed_documents`.
- **Rollback:** Pin immutable image tags (e.g., `ghcr.io/<org>/agentic-medical-rag:<git-sha>`). To roll back, redeploy the previous tag and run `GET /health`, `GET /ready`, and a synthetic smoke query.

### Estimated Monthly Infrastructure Costs (Staging Assumptions — Not Provisioned)

| Option | Persistent Storage | CPU/RAM Fit | Est. Monthly Cost (USD, On-Demand)* | Verdict |
|---|---|---|---|---|
| **AWS EC2 (`t3.medium` / `t3.large`)** | EBS gp3 (20 GB) | 2 vCPU / 4–8 GB fits SentenceTransformers CPU | **~$32 – $65/mo** (+ EBS ~$2/mo) | Lowest ops overhead for Docker Compose staging |
| **AWS ECS Fargate + EFS** | Yes (EFS for ChromaDB) | 2 vCPU / 4 GB task | **~$75 – $120/mo** (+ ALB ~$18/mo) | Strongest AWS path for managed API + UI |
| **Render / Railway** | Persistent disk (10 GB) | 2–4 GB RAM required for PyTorch/MiniLM | **~$25 – $55/mo** | Easiest PaaS staging demo (`MOCK_EMBEDDINGS=true` fits 512 MB tiers ~$7/mo) |
| **Hugging Face Spaces (Docker)** | Persistent storage add-on | CPU Basic (2 vCPU / 16 GB) | **$0 (ephemeral)** / **~$5–$10/mo** storage | Good portfolio UI demo (synthetic data only) |

*\*Illustrative ballpark estimates as of 2026 excluding external LLM token fees, NAT gateways, domain/TLS extras, and multi-AZ HA. Verify live vendor pricing before provisioning. Do not store real PHI on these staging configurations without formal BAA/compliance review.*
