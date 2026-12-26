"""Unit tests for the claim-level evidence validation layer (app/rag/evidence_validator.py)."""

from app.rag.evidence_validator import validate_briefing_evidence


def test_evidence_validator_insufficient_evidence():
    res = validate_briefing_evidence("Anything", retrieved_chunks=[])
    assert res["overall_status"] == "insufficient_evidence"
    assert res["summary"]["insufficient_evidence"] == 1


def test_evidence_validator_supported_claim():
    chunks = [
        {
            "chunk_id": "guideline_kdigo_2025_c0",
            "text": "KDIGO 2025 Standard: SGLT2 inhibitors reduce kidney failure progression and cardiovascular mortality in CKD and Type 2 Diabetes.",
        }
    ]
    draft = "- SGLT2 inhibitors reduce kidney failure progression and cardiovascular mortality in CKD and Type 2 Diabetes. [Ref: guideline_kdigo_2025_c0]"
    res = validate_briefing_evidence(draft, chunks)
    assert res["overall_status"] == "supported"
    assert res["summary"]["supported"] == 1
    assert res["summary"]["unsupported"] == 0


def test_evidence_validator_unsupported_and_missing_ref():
    chunks = [
        {
            "chunk_id": "c1",
            "text": "Target blood pressure for diabetes and CKD is below 130/80 mmHg.",
        }
    ]
    draft = "- Prescribe experimental biologic monoclonal antibody XYZ-999. [Ref: missing_chunk]"
    res = validate_briefing_evidence(draft, chunks)
    assert res["overall_status"] == "unsupported"
    assert res["summary"]["unsupported"] == 1


def test_evidence_validator_conflicting_evidence_detection():
    chunks = [
        {
            "chunk_id": "ada_c0",
            "text": "ACE inhibitors are recommended for T2D patients with proteinuria.",
        },
        {
            "chunk_id": "fda_c0",
            "text": "ACE inhibitors are absolutely contraindicated in bilateral renal artery stenosis.",
        },
    ]
    draft = "- ACE inhibitors are recommended for T2D patients with proteinuria. [Ref: ada_c0]"
    res = validate_briefing_evidence(draft, chunks)
    assert res["overall_status"] == "conflicting_evidence"
    assert len(res["conflicts"]) >= 1
    assert res["summary"]["conflicting_evidence"] >= 1
