"""Centralized configuration management module for Agentic Medical RAG.

Architectural Mechanics:
- Strongly typed settings backed by pydantic-settings.
- Cross-platform dynamic path resolution using pathlib.Path.
- Safe defaults for offline execution without requiring paid API credentials.
- Credential masking to prevent secrets leaking in logs or string representations.
"""

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Application configuration with environment variable overrides and startup validation."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Base Paths
    ROOT_DIR: Path = BASE_DIR
    APP_DIR: Path = BASE_DIR / "app"
    DATA_DIR: Path = BASE_DIR / "data"
    DOCS_DIR: Path = BASE_DIR / "docs"
    VECTOR_DB_DIR: Path = Field(
        default_factory=lambda: Path(os.getenv("VECTOR_DB_PATH", str(BASE_DIR / "vector_db")))
    )

    # Runtime & Mode
    ENVIRONMENT: str = "development"
    MOCK_LLM: bool = True
    LLM_PROVIDER: Literal["mock", "openai", "ollama"] = "mock"
    MOCK_EMBEDDINGS: bool = False
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: Literal["text", "json"] = "text"

    # API Keys, Cloud Models & Local Ollama
    OPENAI_API_KEY: str = ""
    HUGGINGFACE_API_KEY: str = ""
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
    OLLAMA_MODEL: str = "qwen2.5:3b-instruct"
    API_KEY: SecretStr = SecretStr("")
    API_KEYS: SecretStr = SecretStr("")  # Optional comma-separated keys for zero-downtime rotation
    API_KEY_SCOPES: SecretStr = SecretStr(
        ""
    )  # Optional comma-separated `key_id:tenant_id:role:secret` entries
    DEFAULT_TENANT_ID: str = "default"
    MODEL_NAME: str = "gpt-4o-mini"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_REQUEST_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0.0, le=300.0)
    LLM_MAX_RETRIES: int = Field(default=2, ge=0, le=5)

    # Vector Storage
    COLLECTION_NAME: str = "clinical_guidelines"

    # Chunking & Ingestion
    CHUNKING_STRATEGY: Literal["recursive", "fixed", "structure_aware"] = "recursive"
    CHUNK_SIZE: int = Field(default=500, ge=50, le=10000)
    CHUNK_OVERLAP: int = Field(default=100, ge=0, le=5000)
    MAX_UPLOAD_SIZE_MB: int = Field(default=10, ge=1, le=100)

    # Retrieval Configuration
    RETRIEVAL_MODE: Literal["dense", "hybrid", "bm25"] = "hybrid"
    RETRIEVAL_TOP_K: int = Field(default=4, ge=1, le=50)
    SIMILARITY_THRESHOLD: float = Field(default=0.22, ge=0.0, le=1.0)
    # Applied automatically in neural mode to block spurious lexical matches on OOS queries.
    MIN_DENSE_SCORE: float = Field(default=0.42, ge=0.0, le=1.0)
    BM25_WEIGHT: float = Field(default=0.4, ge=0.0, le=1.0)
    DENSE_WEIGHT: float = Field(default=0.6, ge=0.0, le=1.0)

    # Safety & Agent Guardrails
    MAX_AGENT_ITERATIONS: int = Field(default=5, ge=1, le=20)
    ENABLE_CITATION_VALIDATION: bool = True
    ABSTENTION_THRESHOLD: float = Field(default=0.22, ge=0.0, le=1.0)

    # API Host, Security & Server
    # Secure default binds to loopback locally; containers override API_HOST=0.0.0.0 explicitly.
    API_HOST: str = "127.0.0.1"
    API_PORT: int = Field(default=8000, ge=1, le=65535)
    API_REQUEST_TIMEOUT_SECONDS: int = Field(default=30, ge=1, le=300)
    MAX_REQUEST_BODY_BYTES: int = Field(default=2 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)
    RATE_LIMIT_PER_MINUTE: int = Field(default=0, ge=0, le=10000)
    ENABLE_METRICS: bool = True
    CORS_ORIGINS: str = "http://localhost:8501,http://127.0.0.1:8501"

    @model_validator(mode="after")
    def validate_cross_field_constraints(self) -> "Settings":
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.CHUNK_OVERLAP}) must be strictly less than CHUNK_SIZE ({self.CHUNK_SIZE})"
            )
        weight_sum = self.BM25_WEIGHT + self.DENSE_WEIGHT
        if weight_sum <= 0.0:
            raise ValueError("BM25_WEIGHT + DENSE_WEIGHT must be greater than 0.0")
        ollama_url = self.OLLAMA_BASE_URL.strip()
        if ollama_url and not ollama_url.startswith(("http://", "https://")):
            raise ValueError("OLLAMA_BASE_URL must start with 'http://' or 'https://'")
        return self

    @property
    def active_llm_provider(self) -> Literal["mock", "openai", "ollama"]:
        """Resolves the effective LLM provider preserving MOCK_LLM backward compatibility."""
        if self.MOCK_LLM:
            return "mock"
        if self.LLM_PROVIDER == "ollama":
            return "ollama"
        if self.LLM_PROVIDER == "openai":
            return "openai" if self.is_cloud_ready() else "mock"
        return "openai" if self.is_cloud_ready() else "mock"

    @property
    def cors_origins_list(self) -> list[str]:
        if self.CORS_ORIGINS.strip() == "*":
            return ["*"]
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def api_key_value(self) -> str:
        return self.API_KEY.get_secret_value().strip()

    @property
    def api_keys_list(self) -> list[str]:
        """Returns all active non-placeholder API keys (supports zero-downtime rotation)."""
        keys: list[str] = []
        primary = self.api_key_value
        if primary and not primary.startswith("your_"):
            keys.append(primary)
        extra_raw = self.API_KEYS.get_secret_value().strip()
        if extra_raw:
            for item in extra_raw.split(","):
                k = item.strip()
                if k and not k.startswith("your_") and k not in keys:
                    keys.append(k)
        return keys

    @property
    def auth_enabled(self) -> bool:
        return len(self.api_keys_list) > 0

    def ensure_directories(self) -> None:
        """Create necessary directories if they do not exist."""
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
        self.DOCS_DIR.mkdir(parents=True, exist_ok=True)

    def is_cloud_ready(self) -> bool:
        """Check whether valid cloud credentials are provided."""
        return bool(self.OPENAI_API_KEY and not self.OPENAI_API_KEY.startswith("your_"))


settings = Settings()
settings.ensure_directories()
