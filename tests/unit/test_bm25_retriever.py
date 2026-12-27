"""Unit and regression tests for optimized BM25SearchIndex and MedicalRetriever cache invalidation."""

from app.rag.chunking import TextChunk
from app.rag.embeddings import MedicalEmbeddingFunction
from app.rag.retriever import BM25SearchIndex, MedicalRetriever
from app.rag.vector_store import RetrievedChunk, VectorStoreManager
from benchmarks.run_bm25_benchmark import LegacyBM25SearchIndex, build_synthetic_corpus


def _make_chunk(cid: str, text: str, doc_id: str = "doc_1", source: str = "Test") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id=doc_id,
        text=text,
        score=1.0,
        source=source,
        page_number=1,
        section="General",
        metadata={"document_id": doc_id, "source": source},
    )


def test_bm25_empty_corpus_and_empty_query():
    idx = BM25SearchIndex()
    assert idx.search("diabetes", top_k=5) == []

    idx.index_documents([_make_chunk("c1", "ACE inhibitors for diabetic nephropathy")])
    assert idx.search("", top_k=5) == []
    assert idx.search("   !@#  ", top_k=5) == []
    assert idx.search("diabetes", top_k=0) == []

    # Re-indexing empty corpus clears stale state
    idx.index_documents([])
    assert idx.search("ACE inhibitors", top_k=5) == []


def test_bm25_repeated_tokens_and_rare_vs_common_terms():
    docs = [
        _make_chunk("c_common", "patient care guideline patient care monitoring guideline"),
        _make_chunk(
            "c_rare",
            "patient care guideline empagliflozin reduces cardiorenal mortality",
        ),
        _make_chunk(
            "c_repeat",
            "empagliflozin empagliflozin empagliflozin patient care guideline",
        ),
    ]
    idx = BM25SearchIndex()
    idx.index_documents(docs)

    # Rare medical term 'empagliflozin' should strongly outrank common-only doc
    res_rare = idx.search("empagliflozin", top_k=3)
    assert len(res_rare) == 2
    assert res_rare[0][0].chunk_id == "c_repeat"
    assert res_rare[0][1] > res_rare[1][1]

    # Repeated query tokens preserve exact weighting semantics
    res_dup = idx.search("empagliflozin empagliflozin", top_k=3)
    assert len(res_dup) == 2
    assert res_dup[0][0].chunk_id == "c_repeat"


def test_bm25_deterministic_tie_breaking_and_no_chunk_mutation():
    docs = [
        _make_chunk("c_b", "lisinopril target dose hypertension guideline"),
        _make_chunk("c_a", "lisinopril target dose hypertension guideline"),
        _make_chunk("c_c", "lisinopril target dose hypertension guideline"),
    ]
    idx = BM25SearchIndex()
    idx.index_documents(docs)

    results = idx.search("lisinopril", top_k=3)
    assert [c.chunk_id for c, _ in results] == ["c_a", "c_b", "c_c"]
    assert results[0][1] == results[1][1] == results[2][1]

    # Original cached RetrievedChunk score must remain untouched (1.0)
    for orig in idx.corpus_docs:
        assert orig.score == 1.0


def test_bm25_metadata_where_filter():
    docs = [
        _make_chunk("c_ada", "SGLT2 inhibitors diabetic nephropathy", source="ADA"),
        _make_chunk("c_kdigo", "SGLT2 inhibitors diabetic nephropathy", source="KDIGO"),
    ]
    idx = BM25SearchIndex()
    idx.index_documents(docs)

    filtered = idx.search("SGLT2 inhibitors", top_k=5, where_filter={"source": "KDIGO"})
    assert len(filtered) == 1
    assert filtered[0][0].chunk_id == "c_kdigo"


def test_bm25_numerical_parity_with_legacy_implementation():
    corpus = build_synthetic_corpus(60)
    legacy = LegacyBM25SearchIndex()
    optimized = BM25SearchIndex()
    legacy.index_documents(corpus)
    optimized.index_documents(corpus)

    queries = [
        "ACE inhibitors diabetic nephropathy rising creatinine",
        "metformin eGFR lactic acidosis",
        "empagliflozin cardiovascular mortality",
        "pediatric appendectomy",
    ]
    for q in queries:
        leg_scores = [s for _, s in legacy.search(q, top_k=5)]
        opt_scores = [s for _, s in optimized.search(q, top_k=5)]
        assert opt_scores == leg_scores


def test_retriever_invalidates_bm25_on_ingest_and_reset(tmp_path):
    embed = MedicalEmbeddingFunction(force_mock=True)
    vm = VectorStoreManager(
        persist_directory=tmp_path / "vec_inval",
        collection_name="inval_test",
        embedding_function=embed,
    )
    vm.seed_initial_knowledge_base()
    retriever = MedicalRetriever(vector_store=vm, retrieval_mode="bm25", similarity_threshold=0.05)

    # First search initializes BM25 index without the rare token
    before = retriever.retrieve_with_diagnostics("finerenone albuminuria", top_k=3)
    assert len(before.chunks) == 0

    # Add new document chunk containing the rare token
    new_chunk = TextChunk(
        chunk_id="kdigo_finerenone_c0",
        document_id="kdigo_finerenone",
        text="Finerenone is a nonsteroidal mineralocorticoid receptor antagonist recommended for albuminuria in CKD.",
        chunk_index=0,
        source="KDIGO 2025 Addendum",
        page_number=41,
        section="MRA Therapy",
    )
    added = vm.add_chunks([new_chunk])
    assert added == 1

    # Retriever must automatically detect mutated generation/count and find new chunk
    after = retriever.retrieve_with_diagnostics("finerenone albuminuria", top_k=3)
    assert any(c.chunk_id == "kdigo_finerenone_c0" for c in after.chunks)

    # Reset collection must preserve embedding provenance metadata
    vm.reset_collection()
    assert vm.collection.metadata.get("embedding_model") == embed.model_identifier
    assert vm.collection.metadata.get("embedding_mode") == "mock"
    retriever.invalidate_cache()
    assert vm.count() == 0
