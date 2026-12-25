"""Release-gate tests: key rotation, pagination, tenant metadata, log privacy, concurrency, NDCG."""

import concurrent.futures
import logging

import pytest
from fastapi.testclient import TestClient

import app.api.routes as routes
from app.agents.skeptic import SkepticAgent
from app.rag.chunking import TextChunk
from app.rag.embeddings import MedicalEmbeddingFunction
from app.rag.retriever import BM25SearchIndex, MedicalRetriever, _safe_query_digest
from app.rag.vector_store import RetrievedChunk, VectorStoreManager
from app.utils.config import settings
from evaluation.metrics.answer_metrics import compute_claim_level_entailment
from evaluation.metrics.retrieval_metrics import compute_ndcg_at_k


@pytest.fixture
def client():
    return TestClient(routes.app)


def test_api_key_rotation_accepts_primary_and_secondary(client, monkeypatch):
    secret_cls = settings.__class__.model_fields["API_KEY"].annotation
    monkeypatch.setattr(settings, "API_KEY", secret_cls("primary-key-1"))
    monkeypatch.setattr(settings, "API_KEYS", secret_cls("rotated-key-2, rotated-key-3"))

    assert client.get("/diagnostics").status_code == 401
    assert client.get("/diagnostics", headers={"X-API-Key": "primary-key-1"}).status_code == 200
    assert client.get("/diagnostics", headers={"X-API-Key": "rotated-key-2"}).status_code == 200
    assert (
        client.get("/diagnostics", headers={"Authorization": "Bearer rotated-key-3"}).status_code
        == 200
    )
    assert client.get("/diagnostics", headers={"X-API-Key": "revoked-key"}).status_code == 401


def test_documents_pagination_and_validation(client):
    bad = client.get("/documents?offset=-1&limit=10")
    assert bad.status_code == 422
    bad_limit = client.get("/documents?offset=0&limit=500")
    assert bad_limit.status_code == 422

    ok = client.get("/documents?offset=0&limit=2")
    assert ok.status_code == 200
    data = ok.json()
    assert data["offset"] == 0
    assert data["limit"] == 2
    assert len(data["documents"]) <= 2


def test_retriever_logs_do_not_expose_raw_query(tmp_path, caplog):
    embed = MedicalEmbeddingFunction(force_mock=True)
    vm = VectorStoreManager(
        persist_directory=tmp_path / "log_privacy_db",
        collection_name="privacy_col",
        embedding_function=embed,
    )
    vm.seed_initial_knowledge_base()
    retriever = MedicalRetriever(vector_store=vm, retrieval_mode="bm25")
    sensitive_query = "Patient Jane Doe SSN 123-45-6789 diabetic nephropathy"

    with caplog.at_level(logging.INFO, logger="Retriever"):
        retriever.retrieve_with_diagnostics(sensitive_query, top_k=2)

    digest = _safe_query_digest(sensitive_query)
    assert digest.startswith("sha256:")
    assert "Jane Doe" not in caplog.text
    assert "123-45-6789" not in caplog.text


def test_concurrent_retrieval_and_ingestion_thread_safety(tmp_path):
    embed = MedicalEmbeddingFunction(force_mock=True)
    vm = VectorStoreManager(
        persist_directory=tmp_path / "concurrent_db",
        collection_name="conc_col",
        embedding_function=embed,
    )
    vm.seed_initial_knowledge_base()
    retriever = MedicalRetriever(
        vector_store=vm, retrieval_mode="hybrid", similarity_threshold=0.05
    )

    def read_worker(i: int) -> int:
        res = retriever.retrieve_with_diagnostics(f"metformin SGLT2 diabetes query {i}", top_k=3)
        return len(res.chunks)

    def write_worker(i: int) -> int:
        chunk = TextChunk(
            chunk_id=f"conc_doc_{i}_c0",
            document_id=f"conc_doc_{i}",
            text=f"Concurrent clinical supplement {i}: Monitor potassium and eGFR in CKD.",
            chunk_index=0,
            source="Concurrent Test",
        )
        return vm.add_chunks([chunk])

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = []
        for i in range(12):
            futs.append(pool.submit(read_worker, i))
            if i % 3 == 0:
                futs.append(pool.submit(write_worker, i))
        results = [f.result() for f in futs]

    assert all(r >= 0 for r in results)
    assert vm.count() >= 6


def test_skeptic_query_level_raas_vascular_contraindication():
    agent = SkepticAgent()
    res = agent.process(
        {
            "query": "What are the contraindications associated with renin-angiotensin-aldosterone system inhibition in renal vascular disease?",
            "patient_history": "",
            "draft_briefing": "ACE inhibitors and ARBs are contraindicated in bilateral renal artery stenosis.",
            "retrieved_docs": ["FDA black box warning for bilateral renal artery stenosis."],
            "retrieved_chunks": [{"chunk_id": "fda_c0", "score": 0.6}],
        }
    )
    assert res["verified"] is False
    assert any("RENAL_STENOSIS" in f for f in res["safety_flags"])


def test_bm25_stopword_filtering_reduces_spurious_matches():
    docs = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            text="What is the recommended protocol for diabetic nephropathy and creatinine?",
            score=1.0,
            source="Test",
            page_number=1,
            section="General",
        )
    ]
    idx_sw = BM25SearchIndex(remove_stopwords=True)
    idx_sw.index_documents(docs)
    assert idx_sw.search("What is the recommended protocol for", top_k=3) == []

    idx_raw = BM25SearchIndex(remove_stopwords=False)
    idx_raw.index_documents(docs)
    assert len(idx_raw.search("What is the recommended protocol for", top_k=3)) == 1


def test_ndcg_at_k_and_claim_header_exclusion():
    assert compute_ndcg_at_k(["d1", "d2"], {"d1"}, k=2) == pytest.approx(1.0)
    assert compute_ndcg_at_k(["d2", "d1"], {"d1"}, k=2) < 1.0
    assert compute_ndcg_at_k([], set(), k=5) == 1.0
    assert compute_ndcg_at_k(["d1"], set(), k=5) == 0.0

    # Section headings containing "Recommendations:" must NOT be counted as unsupported claims
    answer = (
        "1. Verified Guideline Recommendations:\n"
        "- SGLT2 inhibitors reduce kidney failure progression in CKD. [Ref: c1]\n"
        "2. EVIDENCE-GROUNDED TREATMENT RECOMMENDATIONS:\n"
    )
    chunks = [
        {"chunk_id": "c1", "text": "SGLT2 inhibitors reduce kidney failure progression in CKD."}
    ]
    res = compute_claim_level_entailment(answer, chunks)
    assert res["total_claims"] == 1
    assert res["supported_claims"] == 1
    assert res["claim_lexical_support_ratio"] == 1.0
