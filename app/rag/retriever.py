"""Advanced Medical Document Retriever supporting Dense, Lexical (BM25), and Hybrid strategies.

Architectural Mechanics:
- Dense Vector Retrieval: ChromaDB cosine similarity over clinical embedding space.
- BM25 Lexical Retrieval: Pure-Python Okapi BM25 implementation for exact medical keyword matching.
- Calibrated Hybrid Scoring: Weighted linear combination of absolute dense cosine similarity and normalized BM25 query coverage.
- Absolute Threshold Filtering: Drops candidates below similarity threshold, enabling genuine zero-candidate abstention.
- Provenance Preservation: Preserves chunk IDs, source literature, page numbers, and scores.
"""

import hashlib
import math
import re
import threading
import time
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from app.rag.vector_store import RetrievedChunk, VectorStoreManager
from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger("Retriever")

_TOKEN_RE = re.compile(r"\b[a-z0-9_\-\./%]{2,}\b")

# Domain-general English stopwords excluded from BM25 matching by default to prevent
# spurious lexical floors on out-of-scope questions ("what is the recommended...").
_DEFAULT_STOPWORDS = frozenset(
    {
        "am",
        "an",
        "as",
        "at",
        "be",
        "by",
        "do",
        "go",
        "he",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "no",
        "of",
        "on",
        "or",
        "so",
        "to",
        "up",
        "us",
        "we",
        "the",
        "and",
        "for",
        "are",
        "but",
        "not",
        "you",
        "all",
        "can",
        "had",
        "her",
        "was",
        "one",
        "our",
        "out",
        "has",
        "his",
        "how",
        "its",
        "may",
        "new",
        "now",
        "old",
        "see",
        "two",
        "way",
        "who",
        "did",
        "get",
        "let",
        "put",
        "say",
        "she",
        "too",
        "use",
        "what",
        "when",
        "where",
        "which",
        "why",
        "with",
        "from",
        "this",
        "that",
        "these",
        "those",
        "been",
        "being",
        "both",
        "each",
        "have",
        "more",
        "most",
        "other",
        "some",
        "such",
        "than",
        "then",
        "them",
        "they",
        "will",
        "would",
        "could",
        "should",
        "about",
        "after",
        "again",
        "against",
        "between",
        "during",
        "into",
        "over",
        "under",
        "very",
        "does",
        "done",
        "tell",
        "give",
        "show",
        "recommended",
        "recommendation",
        "protocol",
        "guidelines",
        "guideline",
        "patient",
        "patients",
    }
)


def _safe_query_digest(query: str) -> str:
    """Returns a short non-reversible hash + length for privacy-safe retrieval logs."""
    digest = hashlib.sha256(query.encode("utf-8", errors="ignore")).hexdigest()[:10]
    return f"sha256:{digest} len={len(query)}"


def _matches_where_filter(chunk: RetrievedChunk, where_filter: dict[str, Any] | None) -> bool:
    """Evaluates simple equality ChromaDB-style metadata filters on a chunk."""
    if not where_filter:
        return True
    meta = chunk.metadata or {}
    for key, expected in where_filter.items():
        if key == "$and" and isinstance(expected, list):
            if not all(_matches_where_filter(chunk, sub) for sub in expected):
                return False
        elif key == "$or" and isinstance(expected, list):
            if not any(_matches_where_filter(chunk, sub) for sub in expected):
                return False
        elif isinstance(expected, dict):
            val = meta.get(key)
            if "$eq" in expected and val != expected["$eq"]:
                return False
            if "$ne" in expected and val == expected["$ne"]:
                return False
            if "$in" in expected and val not in expected["$in"]:
                return False
        else:
            if meta.get(key) != expected:
                return False
    return True


class RetrievalDiagnostics(BaseModel):
    """Diagnostics capturing retrieval performance and provenance metadata."""

    query: str
    strategy: str
    candidates_retrieved: int
    chunks_retained: int
    duration_ms: float
    top_scores: list[float] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    sections: list[str] = Field(default_factory=list)
    embedding_mode: str = "neural"
    embedding_model: str = ""
    embedding_is_fallback: bool = False


class RetrievalResult(BaseModel):
    """Complete retrieval output bundle separating text from diagnostic metadata."""

    chunks: list[RetrievedChunk]
    diagnostics: RetrievalDiagnostics

    @property
    def texts(self) -> list[str]:
        return [c.text for c in self.chunks]


class BM25SearchIndex:
    """Okapi BM25 lexical search index with precomputed term frequencies and posting lists.

    Precomputes tokenized documents, term-frequency maps, document length normalization
    coefficients, Robertson-Spärck Jones IDF, and inverted posting lists during indexing.
    Query execution touches only posting lists for terms present in the query and never
    mutates cached RetrievedChunk instances.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75, remove_stopwords: bool = False):
        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self.corpus_docs: list[RetrievedChunk] = []
        self.doc_lengths: list[int] = []
        self._doc_len_norm: list[float] = []
        self.avg_doc_len: float = 0.0
        self.doc_freqs: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.postings: dict[str, list[tuple[int, int]]] = {}

    def _tokenize(self, text: str) -> list[str]:
        """Normalize and tokenize text into lowercase word tokens."""
        tokens = _TOKEN_RE.findall(text.lower())
        if self.remove_stopwords:
            return [t for t in tokens if t not in _DEFAULT_STOPWORDS]
        return tokens

    def index_documents(self, documents: list[RetrievedChunk]) -> None:
        """Build precomputed IDF table and inverted posting lists."""
        self.corpus_docs = list(documents)
        self.doc_lengths = []
        self._doc_len_norm = []
        self.doc_freqs = {}
        self.idf = {}
        self.postings = {}
        self.avg_doc_len = 0.0

        total_docs = len(self.corpus_docs)
        if total_docs == 0:
            return

        for doc_idx, doc in enumerate(self.corpus_docs):
            tokens = self._tokenize(doc.text)
            doc_len = len(tokens)
            self.doc_lengths.append(doc_len)

            for term, tf in Counter(tokens).items():
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1
                posting_list = self.postings.get(term)
                if posting_list is None:
                    self.postings[term] = [(doc_idx, tf)]
                else:
                    posting_list.append((doc_idx, tf))

        self.avg_doc_len = sum(self.doc_lengths) / max(1, total_docs)
        safe_avg_len = max(1.0, self.avg_doc_len)
        base = self.k1 * (1.0 - self.b)
        slope = self.k1 * self.b / safe_avg_len
        self._doc_len_norm = [base + slope * dl for dl in self.doc_lengths]

        # Compute Robertson-Spärck Jones IDF
        for term, df in self.doc_freqs.items():
            val = math.log((total_docs - df + 0.5) / (df + 0.5) + 1.0)
            self.idf[term] = max(0.1, val)

    def search(
        self,
        query: str,
        top_k: int = 5,
        where_filter: dict[str, Any] | None = None,
    ) -> list[tuple[RetrievedChunk, float]]:
        """Compute BM25 scores for the query using inverted posting lists.

        Returns:
            List of (RetrievedChunk copy, normalized_bm25_score in [0.0, 1.0])
            ordered by descending score with deterministic chunk_id tie-breaking.
        """
        if not self.corpus_docs or top_k <= 0:
            return []

        q_tokens = self._tokenize(query)
        if not q_tokens:
            return []

        q_counts = Counter(q_tokens)
        k1_plus_1 = self.k1 + 1.0
        max_query_idf = sum(self.idf.get(t, 0.5) for t in q_counts)
        if max_query_idf <= 0:
            max_query_idf = 1.0
        norm_factor = max_query_idf * k1_plus_1

        raw_scores: dict[int, float] = {}
        postings = self.postings
        idf_map = self.idf
        doc_len_norm = self._doc_len_norm

        for term, q_tf in q_counts.items():
            term_postings = postings.get(term)
            if not term_postings:
                continue
            weighted_idf = idf_map.get(term, 0.5) * k1_plus_1 * q_tf
            for doc_idx, tf in term_postings:
                score_inc = weighted_idf * (tf / (tf + doc_len_norm[doc_idx]))
                raw_scores[doc_idx] = raw_scores.get(doc_idx, 0.0) + score_inc

        if not raw_scores:
            return []

        scored_pairs: list[tuple[int, str, float]] = []
        for doc_idx, raw_s in raw_scores.items():
            if raw_s <= 0:
                continue
            doc = self.corpus_docs[doc_idx]
            if where_filter and not _matches_where_filter(doc, where_filter):
                continue
            normalized_score = min(1.0, round(raw_s / norm_factor, 4))
            scored_pairs.append((doc_idx, doc.chunk_id, normalized_score))

        # Deterministic ordering: highest score first, then chunk_id ascending
        # Only copy the top_k RetrievedChunk Pydantic models to minimize allocations
        scored_pairs.sort(key=lambda x: (-x[2], x[1]))
        return [
            (self.corpus_docs[doc_idx].model_copy(update={"score": score}), score)
            for doc_idx, _, score in scored_pairs[:top_k]
        ]


class MedicalRetriever:
    """Production clinical retriever providing Dense, BM25, and Hybrid RAG retrieval."""

    def __init__(
        self,
        vector_store: VectorStoreManager | None = None,
        retrieval_mode: str | None = None,
        similarity_threshold: float | None = None,
        min_dense_score: float | None = None,
        remove_stopwords: bool = True,
    ):
        self.vector_store = vector_store or VectorStoreManager()
        self.retrieval_mode = retrieval_mode or settings.RETRIEVAL_MODE
        self.similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else settings.SIMILARITY_THRESHOLD
        )
        # Apply calibrated dense relevance gate in neural mode by default;
        # skip automatic gate in deterministic CRC32 mock mode where dense scores are sparse.
        if min_dense_score is not None:
            self.min_dense_score = min_dense_score
        elif not self.vector_store.embedding_function.is_mock:
            self.min_dense_score = settings.MIN_DENSE_SCORE
        else:
            self.min_dense_score = 0.0
        self.bm25_index = BM25SearchIndex(remove_stopwords=remove_stopwords)
        self._bm25_initialized = False
        self._synced_generation: int = -1
        self._synced_count: int = -1
        self._sync_lock = threading.RLock()

    def invalidate_cache(self) -> None:
        """Marks the in-memory BM25 index stale so it rebuilds on next lexical/hybrid query."""
        with self._sync_lock:
            self._bm25_initialized = False
            self._synced_generation = -1
            self._synced_count = -1

    def _sync_bm25_index(self) -> None:
        """Initializes or rebuilds the in-memory BM25 index whenever ChromaDB mutates."""
        with self._sync_lock:
            count = self.vector_store.count()
            if count == 0:
                self.vector_store.seed_initial_knowledge_base()
                count = self.vector_store.count()

            current_gen = getattr(self.vector_store, "generation", 0)
            needs_rebuild = (
                not self._bm25_initialized
                or self._synced_generation != current_gen
                or self._synced_count != count
            )

            if needs_rebuild and count > 0:
                all_docs = self.vector_store.collection.get(include=["documents", "metadatas"])
                docs_list = all_docs.get("documents") or []
                ids_list = all_docs.get("ids") or []
                meta_list = all_docs.get("metadatas") or []

                chunk_objects = []
                for cid, doc_text, meta in zip(ids_list, docs_list, meta_list, strict=False):
                    meta = meta or {}
                    chunk_objects.append(
                        RetrievedChunk(
                            chunk_id=cid,
                            document_id=meta.get("document_id", "doc_default"),
                            text=doc_text,
                            score=1.0,
                            source=meta.get("source", "Standard Guidelines"),
                            page_number=meta.get("page_number", 1),
                            section=meta.get("section", "General"),
                            metadata=meta,
                        )
                    )

                self.bm25_index.index_documents(chunk_objects)
                self._bm25_initialized = True
                self._synced_generation = current_gen
                self._synced_count = count

    def retrieve_with_diagnostics(
        self,
        query: str,
        top_k: int = 4,
        strategy: str | None = None,
        where_filter: dict[str, Any] | None = None,
        similarity_threshold: float | None = None,
    ) -> RetrievalResult:
        """Executes retrieval with full telemetry and metadata provenance."""
        start_time = time.perf_counter()
        mode = strategy or self.retrieval_mode
        threshold = (
            similarity_threshold if similarity_threshold is not None else self.similarity_threshold
        )

        logger.info(
            f"Retrieving for query ({_safe_query_digest(query)}) [Strategy: {mode}, TopK: {top_k}]"
        )

        if mode == "bm25":
            self._sync_bm25_index()
            scored_bm25 = self.bm25_index.search(query, top_k=top_k, where_filter=where_filter)
            candidates = len(scored_bm25)
            final_chunks = [
                chunk.model_copy(update={"score": s}) for chunk, s in scored_bm25 if s >= threshold
            ]

        elif mode == "dense":
            dense_chunks = self.vector_store.query(
                query_text=query,
                top_k=top_k,
                where_filter=where_filter,
                similarity_threshold=threshold,
            )
            candidates = len(dense_chunks)
            final_chunks = dense_chunks

        elif mode == "rrf":
            # Reciprocal Rank Fusion (Cormack et al., k=60) for experimental comparison
            self._sync_bm25_index()
            dense_chunks = self.vector_store.query(
                query_text=query,
                top_k=top_k * 2,
                where_filter=where_filter,
                similarity_threshold=max(0.0, self.min_dense_score),
            )
            bm25_results = self.bm25_index.search(query, top_k=top_k * 2, where_filter=where_filter)
            candidates = len(dense_chunks) + len(bm25_results)
            rrf_k = 60.0
            rrf_scores: dict[str, float] = {}
            all_chunk_map: dict[str, RetrievedChunk] = {}

            for rank, chunk in enumerate(dense_chunks, start=1):
                all_chunk_map[chunk.chunk_id] = chunk
                rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (
                    rrf_k + rank
                )
            for rank, (chunk, _) in enumerate(bm25_results, start=1):
                if chunk.chunk_id not in all_chunk_map:
                    all_chunk_map[chunk.chunk_id] = chunk
                rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (
                    rrf_k + rank
                )

            max_rrf = 2.0 / (rrf_k + 1.0)
            scored_rrf: list[tuple[RetrievedChunk, float]] = []
            for cid, raw_rrf in rrf_scores.items():
                norm_rrf = round(min(1.0, raw_rrf / max_rrf), 4)
                if norm_rrf >= threshold:
                    scored_rrf.append(
                        (all_chunk_map[cid].model_copy(update={"score": norm_rrf}), norm_rrf)
                    )
            scored_rrf.sort(key=lambda x: (-x[1], x[0].chunk_id))
            final_chunks = [c for c, _ in scored_rrf[:top_k]]

        else:
            # HYBRID RETRIEVAL: Calibrated linear combination of Dense Cosine + Normalized BM25
            self._sync_bm25_index()
            dense_chunks = self.vector_store.query(
                query_text=query,
                top_k=top_k * 2,
                where_filter=where_filter,
                similarity_threshold=0.0,
            )
            bm25_results = self.bm25_index.search(query, top_k=top_k * 2, where_filter=where_filter)
            candidates = len(dense_chunks) + len(bm25_results)

            bm25_scores = {chunk.chunk_id: score for chunk, score in bm25_results}
            dense_scores = {chunk.chunk_id: chunk.score for chunk in dense_chunks}

            all_chunk_map = {}
            for chunk in dense_chunks:
                all_chunk_map[chunk.chunk_id] = chunk
            for chunk, _ in bm25_results:
                if chunk.chunk_id not in all_chunk_map:
                    all_chunk_map[chunk.chunk_id] = chunk

            # Optional minimum dense relevance gate prevents spurious lexical matches
            # on out-of-scope queries when dense similarity indicates unrelated domain.
            scored_candidates: list[tuple[RetrievedChunk, float]] = []
            for cid, chunk in all_chunk_map.items():
                s_dense = dense_scores.get(cid, 0.0)
                s_bm25 = bm25_scores.get(cid, 0.0)

                if self.min_dense_score > 0.0 and s_dense < self.min_dense_score:
                    continue

                hybrid_score = round(
                    (settings.DENSE_WEIGHT * s_dense) + (settings.BM25_WEIGHT * s_bm25),
                    4,
                )

                if hybrid_score >= threshold:
                    scored_candidates.append(
                        (chunk.model_copy(update={"score": hybrid_score}), hybrid_score)
                    )

            # Deterministic ranking: highest hybrid score first, then chunk_id ascending
            scored_candidates.sort(key=lambda x: (-x[1], x[0].chunk_id))
            final_chunks = [chunk for chunk, _ in scored_candidates[:top_k]]

        duration = (time.perf_counter() - start_time) * 1000.0

        emb_fn = self.vector_store.embedding_function
        diagnostics = RetrievalDiagnostics(
            query=query,
            strategy=mode,
            candidates_retrieved=candidates,
            chunks_retained=len(final_chunks),
            duration_ms=round(duration, 2),
            top_scores=[c.score for c in final_chunks],
            chunk_ids=[c.chunk_id for c in final_chunks],
            sources=[c.source for c in final_chunks],
            sections=[c.section for c in final_chunks],
            embedding_mode=getattr(
                emb_fn, "embedding_mode", "mock_configured" if emb_fn.is_mock else "neural"
            ),
            embedding_model=emb_fn.model_identifier,
            embedding_is_fallback=bool(getattr(emb_fn, "is_fallback", False)),
        )

        logger.info(
            f"Retrieval complete in {duration:.2f}ms. Retained {len(final_chunks)}/{candidates} chunks."
        )
        return RetrievalResult(chunks=final_chunks, diagnostics=diagnostics)

    def retrieve_documents(self, query: str, top_k: int = 3) -> list[str]:
        """Backward-compatible retrieval returning document text snippets."""
        res = self.retrieve_with_diagnostics(query=query, top_k=top_k)
        return res.texts
