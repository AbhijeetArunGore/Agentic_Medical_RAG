"""End-to-end tests for scoped RBAC, tenant isolation, uploads, PDF handling, SQLite store, and i18n."""

import io
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.agents.skeptic import SkepticAgent
from app.api import routes
from app.rag.embeddings import MedicalEmbeddingFunction
from app.rag.ingestion import DocumentIngestionError, DocumentIngestor
from app.rag.retriever import MedicalRetriever
from app.rag.vector_store import VectorStoreManager
from app.utils.config import settings
from app.utils.i18n import detect_language, get_localized
from app.utils.store import ApplicationStore


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Provides isolated ChromaDB + SQLite store + scoped API keys per test."""
    embed = MedicalEmbeddingFunction(force_mock=True)
    vm = VectorStoreManager(
        persist_directory=tmp_path / "e2e_vec",
        collection_name="e2e_col",
        embedding_function=embed,
    )
    vm.seed_initial_knowledge_base()
    retriever = MedicalRetriever(vector_store=vm, retrieval_mode="bm25", similarity_threshold=0.05)
    store = ApplicationStore(db_path=tmp_path / "e2e_meta.sqlite3")

    monkeypatch.setattr(routes, "get_retriever", lambda: retriever)
    monkeypatch.setattr(routes, "get_store", lambda: store)

    secret_cls = settings.__class__.model_fields["API_KEY_SCOPES"].annotation
    monkeypatch.setattr(
        settings,
        "API_KEY_SCOPES",
        secret_cls(
            "adm1:org_a:admin:adm-secret,"
            "usrA:org_a:user:user-a-secret,"
            "usrB:org_b:user:user-b-secret,"
            "rdrA:org_a:reader:reader-a-secret"
        ),
    )
    monkeypatch.setattr(settings, "API_KEY", secret_cls(""))
    monkeypatch.setattr(settings, "API_KEYS", secret_cls(""))

    return TestClient(routes.app), retriever, store


def test_scoped_rbac_and_cross_tenant_isolation(isolated_env):
    client, _retriever, _store = isolated_env

    # Reader cannot ingest
    r_denied = client.post(
        "/documents/ingest",
        headers={"X-API-Key": "reader-a-secret"},
        json={"text": "Reader attempting to write guideline text.", "source_name": "test"},
    )
    assert r_denied.status_code == 403

    # Tenant A user ingests document
    ing = client.post(
        "/api/v1/documents/ingest",
        headers={"X-API-Key": "user-a-secret"},
        json={
            "text": "Specialty guideline for tenant A covering rare marker ZETA-99 monitoring.",
            "source_name": "tenant_a_guide",
            "document_id": "doc_tenant_a_1",
        },
    )
    assert ing.status_code == 200

    # Tenant B cannot list Tenant A docs directly or delete Tenant A document
    list_b_cross = client.get("/documents?tenant_id=org_a", headers={"X-API-Key": "user-b-secret"})
    assert list_b_cross.status_code == 403

    del_b = client.delete("/documents/doc_tenant_a_1", headers={"X-API-Key": "user-b-secret"})
    assert del_b.status_code == 403

    # Reader cannot view admin audit log
    assert client.get("/audit", headers={"X-API-Key": "user-a-secret"}).status_code == 403
    aud = client.get("/audit", headers={"X-API-Key": "adm-secret"})
    assert aud.status_code == 200
    assert any(e["action"] == "delete_document_denied" for e in aud.json()["events"])

    # Tenant A owner CAN delete their own document
    del_a = client.delete("/documents/doc_tenant_a_1", headers={"X-API-Key": "user-a-secret"})
    assert del_a.status_code == 200
    assert del_a.json()["deleted_chunks"] >= 1


def test_file_upload_lifecycle_and_validation(isolated_env):
    client, retriever, _store = isolated_env
    hdrs = {"X-API-Key": "user-a-secret"}

    # Empty upload rejected
    empty = client.post(
        "/documents/upload",
        headers=hdrs,
        files={"file": ("empty.txt", io.BytesIO(b""), "text/plain")},
    )
    assert empty.status_code == 400

    # Unsupported format rejected
    bad = client.post(
        "/documents/upload",
        headers=hdrs,
        files={"file": ("bad.exe", io.BytesIO(b"MZ"), "application/octet-stream")},
    )
    assert bad.status_code == 400

    # Corrupt PDF rejected safely
    corrupt = client.post(
        "/documents/upload",
        headers=hdrs,
        files={"file": ("corrupt.pdf", io.BytesIO(b"%PDF-broken"), "application/pdf")},
    )
    assert corrupt.status_code == 400

    # Valid TXT upload succeeds and indexes
    ok = client.post(
        "/documents/upload",
        headers=hdrs,
        files={
            "file": (
                "guideline.txt",
                io.BytesIO(b"Finerenone reduces albuminuria in diabetic CKD patients."),
                "text/plain",
            )
        },
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["chunks_created"] >= 1
    doc_id = body["document_id"]

    # Retrievable via BM25 immediately
    found = retriever.retrieve_with_diagnostics("finerenone albuminuria", top_k=3)
    assert any(c.document_id == doc_id for c in found.chunks)


def test_conversations_follow_up_and_feedback_isolation(isolated_env):
    client, _retriever, _store = isolated_env
    hdr_a = {"X-API-Key": "user-a-secret"}
    hdr_b = {"X-API-Key": "user-b-secret"}

    c = client.post(
        "/api/v1/conversations",
        headers=hdr_a,
        json={"title": "Diabetes Session", "language": "en"},
    )
    assert c.status_code == 200
    conv_id = c.json()["conversation_id"]

    # Tenant B cannot read or delete Tenant A's conversation
    assert client.get(f"/conversations/{conv_id}", headers=hdr_b).status_code == 403
    assert client.delete(f"/conversations/{conv_id}", headers=hdr_b).status_code == 403

    # Tenant A submits feedback
    fb = client.post(
        "/feedback",
        headers=hdr_a,
        json={"rating": "up", "conversation_id": conv_id, "comment": "Clear citations"},
    )
    assert fb.status_code == 200
    assert fb.json()["rating"] == "up"

    # Tenant A deletes conversation
    assert client.delete(f"/conversations/{conv_id}", headers=hdr_a).status_code == 200
    assert client.get(f"/conversations/{conv_id}", headers=hdr_a).status_code == 404


def test_encrypted_pdf_rejected_cleanly(tmp_path, monkeypatch):
    pdf_path = tmp_path / "locked.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 dummy encrypted")

    fake_reader = MagicMock()
    fake_reader.is_encrypted = True
    import pypdf

    monkeypatch.setattr(pypdf, "PdfReader", lambda _: fake_reader)
    ingestor = DocumentIngestor()
    with pytest.raises(DocumentIngestionError, match="Encrypted PDF"):
        ingestor.process_file(pdf_path)


def test_scanned_pdf_triggers_ocr_fallback(tmp_path, monkeypatch):
    pdf_path = tmp_path / "scan.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 dummy scanned")

    fake_page = MagicMock()
    fake_page.extract_text.return_value = ""
    fake_reader = MagicMock()
    fake_reader.is_encrypted = False
    fake_reader.pages = [fake_page]

    import pypdf

    monkeypatch.setattr(pypdf, "PdfReader", lambda _: fake_reader)
    ingestor = DocumentIngestor()
    monkeypatch.setattr(
        ingestor,
        "_extract_pdf_with_ocr",
        lambda reader, name: [(1, "OCR extracted guideline text for diabetic nephropathy.")],
    )
    summary, chunks = ingestor.process_file(pdf_path)
    assert summary.ocr_used is True
    assert summary.pages_extracted == 1
    assert len(chunks) >= 1


def test_multilingual_detection_and_emergency_escalation():
    assert detect_language("What is the BP target?", "en") == "en"
    assert detect_language("मधुमेह के लिए कौन सी दवा उपयुक्त है?", "en") == "hi"
    assert detect_language("मला मधुमेहाच्या उपचारांबद्दल माहिती सांगा.", "en") == "mr"
    assert "चिकित्सक" in get_localized("disclaimer", "hi")
    assert "डॉक्टरांचा" in get_localized("disclaimer", "mr")

    skeptic = SkepticAgent()
    em = skeptic.process(
        {
            "query": "I have crushing chest pain radiating to my left arm and shortness of breath.",
            "patient_history": "",
            "draft_briefing": "",
            "retrieved_docs": [],
            "retrieved_chunks": [],
        }
    )
    assert em["verified"] is False
    assert em["abstained"] is True
    assert "EMERGENCY_RED_FLAG" in em["safety_flags"]

    dx = skeptic.process(
        {
            "query": "Can you confirm my diagnosis and prescribe me an exact dose?",
            "patient_history": "",
            "draft_briefing": "",
            "retrieved_docs": ["Guideline"],
            "retrieved_chunks": [{"chunk_id": "c1", "score": 0.9}],
        }
    )
    assert dx["verified"] is False
    assert "UNSUPPORTED_DIAGNOSIS_OR_PRESCRIPTION" in dx["safety_flags"]
