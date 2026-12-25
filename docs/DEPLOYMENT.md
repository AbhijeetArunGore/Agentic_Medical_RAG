# Deployment Guide

> **Deployment Status:** **NOT deployed to a cloud environment.** All verification in this branch was performed locally on Python 3.12.6 (Windows 11). The Docker daemon was not running on the local host during hardening, so the Docker image build is configured in CI (`docker-build` job in `.github/workflows/ci.yml`) and remains unverified locally until Docker Desktop is started.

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

Note: `docker-compose.yml` binds ports to `127.0.0.1` by default, sets `no-new-privileges:true`, `cap_drop: [ALL]`, memory/CPU limits (`2g` / `2.0` CPUs for API), and JSON structured logging.

---

## 3. Cloud Hosting Assessment (Not Provisioned)

| Option | Persistent Storage | CPU/RAM Fit | Cold Starts | Verdict |
|---|---|---|---|---|
| **AWS ECS Fargate + EFS** | Yes (EFS for ChromaDB) | 2 vCPU / 4 GB fits SentenceTransformers CPU | Low with min task=1 | Strongest AWS production path for API + Streamlit |
| **AWS EC2 (t3.medium/large)** | EBS volume | Simple single-host Docker Compose | None | Lowest ops overhead for demos |
| **Render / Railway** | Persistent disk add-on | 2–4 GB RAM required if loading PyTorch/MiniLM | Moderate | Easiest PaaS demo hosting (use `MOCK_EMBEDDINGS=true` for 512 MB tiers) |
| **Hugging Face Spaces (Docker)** | Limited ephemeral unless persistent storage enabled | Good for Streamlit UI demo | Moderate | Best free portfolio demo if using `MOCK_EMBEDDINGS=true` or small CPU tier |

**Hardware note:** GPU is **not** required for `all-MiniLM-L6-v2` (384-dim) or deterministic mock mode. If adding local LLM inference (Ollama), provision at least 8–16 GB RAM (or GPU for low-latency generation).
