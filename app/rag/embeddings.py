"""Embedding generation for medical document indexing and similarity retrieval.

Architectural Mechanics:
- ChromaDB EmbeddingFunction Protocol: Directly pluggable into Chroma collections.
- Model Flexibility: Uses SentenceTransformers (`all-MiniLM-L6-v2` by default) when available.
- Deterministic Offline Fallback: Synthesizes deterministic 384-dimensional L2-normalized
  semantic vectors using character/token n-gram hashing for offline testing and CI environments.
"""

import zlib

import numpy as np
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger("Embeddings")


def _deterministic_hash_vector(text: str, dim: int = 384) -> list[float]:
    """Generates a deterministic unit-normalized pseudo-embedding for zero-network testing.

    Uses word n-grams and process-stable CRC32 hashing so texts with overlapping medical terminology
    produce consistent, meaningful cosine similarity across separate Python processes.
    """
    words = text.lower().split()
    vec = np.zeros(dim, dtype=np.float32)

    if not words:
        vec[0] = 1.0
        return vec.tolist()

    for word in words:
        # Process-stable CRC32 hash into vector dimensions
        h = zlib.crc32(word.encode("utf-8"))
        idx = h % dim
        val = ((h >> 8) % 1000) / 500.0 - 1.0
        vec[idx] += val

    # Add bigram hashes for localized sequence sensitivity
    for i in range(len(words) - 1):
        bigram = f"{words[i]}_{words[i+1]}"
        h = zlib.crc32(bigram.encode("utf-8"))
        idx = h % dim
        val = ((h >> 8) % 1000) / 500.0 - 1.0
        vec[idx] += val * 1.5

    # L2 normalize
    norm = np.linalg.norm(vec)
    if norm > 1e-12:
        vec = vec / norm
    else:
        vec[0] = 1.0

    return vec.tolist()


class MedicalEmbeddingFunction(EmbeddingFunction[Documents]):
    """ChromaDB-compatible embedding function with deterministic fallback."""

    def __init__(
        self,
        model_name: str = settings.EMBEDDING_MODEL,
        force_mock: bool = False,
    ):
        self.model_name = model_name
        self.force_mock = force_mock
        self._st_model = None
        self._initialization_attempted = False
        self._fallback_reason: str | None = None

    @property
    def is_mock(self) -> bool:
        """Indicates whether this embedding function operates in deterministic mock mode."""
        if self.force_mock or settings.MOCK_EMBEDDINGS:
            return True
        model = self._get_model()
        return model is None

    @property
    def is_fallback(self) -> bool:
        """True only when neural embeddings were requested but fell back to CRC32 offline vectors."""
        if self.force_mock or settings.MOCK_EMBEDDINGS:
            return False
        return self._get_model() is None

    @property
    def embedding_mode(self) -> str:
        """Returns explicit mode: 'neural', 'mock_configured', or 'mock_fallback'."""
        if self.force_mock or settings.MOCK_EMBEDDINGS:
            return "mock_configured"
        if self._get_model() is not None:
            return "neural"
        return "mock_fallback"

    @property
    def fallback_reason(self) -> str | None:
        """Returns error class when neural embeddings fell back, else None."""
        return self._fallback_reason

    @property
    def model_identifier(self) -> str:
        """Returns stable identifier string for the active embedding model."""
        if self.is_mock:
            return "mock-crc32-384d"
        return self.model_name

    def _get_model(self):
        import os

        # Fast path for forced mock or explicitly configured mock embeddings
        if self.force_mock or settings.MOCK_EMBEDDINGS:
            return None

        if not self._initialization_attempted:
            self._initialization_attempted = True
            try:
                import sys

                sys.modules.setdefault("tensorflow", None)
                os.environ.setdefault("USE_TF", "0")
                os.environ.setdefault("USE_TORCH", "1")
                os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                from sentence_transformers import SentenceTransformer

                logger.info(f"Loading SentenceTransformer: {self.model_name}")
                self._st_model = SentenceTransformer(self.model_name, local_files_only=True)
                self._fallback_reason = None
            except Exception as e:  # noqa: BLE001
                self._fallback_reason = e.__class__.__name__
                logger.warning(
                    f"SentenceTransformer unavailable or cache missing ({e}). "
                    "Using deterministic offline fallback embeddings (not equivalent to neural retrieval)."
                )
                self._st_model = None

        return self._st_model

    def __call__(self, input: Documents) -> Embeddings:
        """Embed a batch of document strings."""
        model = self._get_model()
        if model is not None:
            try:
                embeddings = model.encode(input, convert_to_numpy=True, normalize_embeddings=True)
                return embeddings.tolist()
            except Exception as e:  # noqa: BLE001
                self._fallback_reason = e.__class__.__name__
                logger.warning(f"Error during neural embedding inference ({e}); falling back.")

        return [_deterministic_hash_vector(doc) for doc in input]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Convenience method for LangChain compatibility."""
        return self(texts)

    def embed_query(
        self, input: str | list[str] | None = None, text: str | None = None
    ) -> list[list[float]] | list[float]:
        """Embedding method compatible with both ChromaDB (input=...) and LangChain (text=...)."""
        target = input if input is not None else text
        if target is None:
            raise ValueError("Must provide either 'input' or 'text'")
        if isinstance(target, str):
            # If called as LangChain embed_query(text) or single string
            return self([target])[0]
        # If called by ChromaDB as embed_query(input=['query1', 'query2'])
        return self(target)
