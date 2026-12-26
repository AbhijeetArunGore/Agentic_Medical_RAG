# ==============================================================================
# Multi-Stage Hardened Dockerfile for Agentic Medical RAG Microservice
# ==============================================================================

# ----------------- STAGE 1: Builder -----------------
FROM python:3.11.11-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /install

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0,<3.0.0" && \
    pip install -r requirements.txt

# ----------------- STAGE 2: Runtime -----------------
FROM python:3.11.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app" \
    ENVIRONMENT="production" \
    VECTOR_DB_PATH="/app/vector_db" \
    HF_HOME="/home/appuser/.cache/huggingface" \
    LOG_FORMAT="json"

WORKDIR /app

# Install minimal curl for container health check
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy isolated virtualenv (CPU-only PyTorch + runtime deps) from builder stage
COPY --from=builder /opt/venv /opt/venv

# Create non-root user and persistent directories
RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -s /usr/sbin/nologin -m appuser && \
    mkdir -p /app/vector_db /app/data /app/docs /home/appuser/.cache/huggingface && \
    chown -R appuser:appgroup /app /home/appuser/.cache

# Copy application source code (.dockerignore excludes secrets, caches, venv, vector_db)
COPY --chown=appuser:appgroup app /app/app
COPY --chown=appuser:appgroup data /app/data
COPY --chown=appuser:appgroup evaluation /app/evaluation
COPY --chown=appuser:appgroup main.py pyproject.toml /app/

# Switch to non-root runtime user
USER appuser

STOPSIGNAL SIGTERM

# Healthcheck probe
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

EXPOSE 8000 8501

CMD ["uvicorn", "app.api.routes:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-keep-alive", "30"]
