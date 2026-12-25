"""Evidence validation layer classifying clinical briefing claims against retrieved chunks.

Distinguishes five verification states (heuristic lexical + rule-based, NOT formal NLI):
- supported: Cited claim has strong non-stopword lexical overlap (>= 0.35) with its source chunk.
- partially_supported: Cited claim has weak/partial overlap (0.15 - 0.34) with its source chunk.
- unsupported: Claim references a missing chunk or has minimal overlap (< 0.15).
- conflicting_evidence: Retrieved evidence contains both a therapeutic recommendation (e.g., ACEi/ARB)
  and a black-box contraindication warning relevant to the same drug class.
- insufficient_evidence: No retrieved evidence chunks meet confidence thresholds.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal

ClaimStatus = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "conflicting_evidence",
    "insufficient_evidence",
]

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "been",
        "into",
        "have",
        "has",
        "had",
        "not",
        "but",
        "its",
        "patient",
        "patients",
        "clinical",
        "guideline",
        "guidelines",
        "recommended",
        "recommend",
    }
)

_REF_RE = re.compile(r"\[Ref:\s*([A-Za-z0-9_\-\.]+)\]", re.IGNORECASE)
_TOKEN_RE = re.compile(r"\b[a-z0-9]{3,}\b")


def _detect_evidence_conflicts(retrieved_chunks: List[Dict[str, Any]]) -> List[str]:
    """Detects conflicting guidance within retrieved chunks (e.g., ACEi rec vs contraindication)."""
    texts = [str(c.get("text", "")).lower() for c in retrieved_chunks]
    conflicts: List[str] = []

    has_ace_rec = any(("ace inhibitor" in t or "arb" in t) and "recommended" in t for t in texts)
    has_ace_contra = any(
        ("ace inhibitor" in t or "arb" in t) and "contraindicated" in t for t in texts
    )
    if has_ace_rec and has_ace_contra:
        conflicts.append(
            "ACEi/ARB therapy has both a guideline recommendation and an absolute contraindication "
            "in the retrieved evidence; patient vascular status must be verified."
        )

    has_metformin_rec = any("metformin" in t and "dose" in t for t in texts)
    has_metformin_contra = any("metformin" in t and "contraindicated" in t for t in texts)
    if has_metformin_rec and has_metformin_contra:
        conflicts.append(
            "Metformin dosing depends on eGFR threshold: dose reduction at 30-44 vs "
            "contraindication below 30 mL/min/1.73m2."
        )

    return conflicts


def validate_briefing_evidence(
    draft_briefing: str,
    retrieved_chunks: List[Dict[str, Any]],
    strong_threshold: float = 0.35,
    partial_threshold: float = 0.15,
) -> Dict[str, Any]:
    """Validates claims inside a draft briefing against retrieved chunk provenance."""
    if not retrieved_chunks:
        return {
            "overall_status": "insufficient_evidence",
            "conflicts": [],
            "claims": [],
            "summary": {
                "supported": 0,
                "partially_supported": 0,
                "unsupported": 0,
                "conflicting_evidence": 0,
                "insufficient_evidence": 1,
            },
        }

    chunk_map: Dict[str, str] = {}
    for c in retrieved_chunks:
        cid = str(c.get("chunk_id", "")).lower()
        if cid:
            chunk_map[cid] = str(c.get("text", "")).lower()

    conflicts = _detect_evidence_conflicts(retrieved_chunks)
    claim_results: List[Dict[str, Any]] = []
    counts = {
        "supported": 0,
        "partially_supported": 0,
        "unsupported": 0,
        "conflicting_evidence": 0,
        "insufficient_evidence": 0,
    }

    for raw_line in draft_briefing.splitlines():
        line = raw_line.strip()
        if not line.startswith("- "):
            continue
        if line.lower().startswith("- patient trend flagged:"):
            continue

        m = _REF_RE.search(line)
        cited_id = m.group(1).lower() if m else None
        if not cited_id or cited_id not in chunk_map:
            status: ClaimStatus = "unsupported"
            overlap = 0.0
        else:
            # Strip citation marker before measuring overlap
            clean_claim = _REF_RE.sub("", line).lower()
            claim_tokens = set(_TOKEN_RE.findall(clean_claim)) - _STOPWORDS
            chunk_tokens = set(_TOKEN_RE.findall(chunk_map[cited_id]))
            overlap = (
                len(claim_tokens & chunk_tokens) / float(len(claim_tokens)) if claim_tokens else 0.0
            )
            if overlap >= strong_threshold:
                status = "supported"
            elif overlap >= partial_threshold:
                status = "partially_supported"
            else:
                status = "unsupported"

        counts[status] += 1
        claim_results.append(
            {
                "claim": line[:160],
                "cited_chunk_id": cited_id,
                "lexical_overlap": round(overlap, 4),
                "status": status,
            }
        )

    if conflicts:
        counts["conflicting_evidence"] = len(conflicts)

    if counts["unsupported"] > 0:
        overall: ClaimStatus = "unsupported"
    elif conflicts:
        overall = "conflicting_evidence"
    elif counts["partially_supported"] > 0:
        overall = "partially_supported"
    else:
        overall = "supported"

    return {
        "overall_status": overall,
        "conflicts": conflicts,
        "claims": claim_results,
        "summary": counts,
    }
