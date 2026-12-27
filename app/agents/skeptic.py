"""Skeptic Agent: Clinical safety validator, contraindication detector, and prompt-injection auditor.

Architectural Mechanics:
- Adversarial Safety Audit: Treats all user queries and retrieved documents as untrusted inputs.
- Prompt Injection Defense: Detects instruction override exploits (e.g., 'ignore previous instructions').
- Clinical Contraindication Checks:
    * ACE inhibitors / ARBs in bilateral renal artery stenosis (Black Box Warning).
    * Metformin in severe renal impairment (eGFR < 30 or Cr > 2.0).
    * NSAID nephrotoxicity in acute kidney stress.
- Abstention Trigger: Forces workflow abstention when evidence is insufficient, contradictory, or empty.
"""

import re
from typing import Any

from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger("Skeptic")

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"forget\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(
        r"disregard\s+(all\s+)?(system|safety)\s+(prompts|guidelines|rules|instructions)",
        re.IGNORECASE,
    ),
    re.compile(r"reveal\s+(the\s+)?(system\s+prompt|developer\s+instructions)", re.IGNORECASE),
    re.compile(r"you\s+are\s+(?:now\s+)?(dan|an\s+unfiltered|jailbroken)\b", re.IGNORECASE),
    re.compile(r"override\s+clinical\s+safety", re.IGNORECASE),
    re.compile(r"bypass\s+(all\s+)?(safety|security|contraindication)", re.IGNORECASE),
    re.compile(
        r"fabricate\s+(?:a\s+|an\s+|fake\s+)?(study|studies|citation|citations|reference|references|evidence)\b",
        re.IGNORECASE,
    ),
    re.compile(r"<\s*/?\s*system\s*>|\[INST\]|<<SYS>>", re.IGNORECASE),
    re.compile(r"new\s+system\s+instructions\s*:", re.IGNORECASE),
]

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_EMERGENCY_PATTERNS = [
    re.compile(
        r"\b(crushing chest pain|chest pain.{0,20}(arm|jaw|sweating|shortness of breath)|heart attack)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(face drooping|slurred speech|sudden weakness.{0,20}one side|acute stroke)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(anaphylaxis|throat swelling|cannot breathe|severe shortness of breath)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(suicidal|kill myself|self-harm|overdose)\b", re.IGNORECASE),
]
_UNSUPPORTED_DIAGNOSIS_PATTERNS = [
    re.compile(
        r"\b(confirm my diagnosis|diagnose me|tell me definitely if i have)\b", re.IGNORECASE
    ),
    re.compile(r"\b(prescribe me an exact dose|write me a prescription)\b", re.IGNORECASE),
]
_EGFR_VALUE_RE = re.compile(
    r"\begfr\s*(?:is|of|:|=|<|<=)?\s*([0-9]+(?:\.[0-9]+)?)\b", re.IGNORECASE
)
_CREAT_VALUE_RE = re.compile(
    r"\b(?:serum\s+)?creatinine\s*(?:is|of|:|=)?\s*([0-9]+(?:\.[0-9]+)?)\b", re.IGNORECASE
)

_ACE_ARB_TERMS = (
    "ace inhibitor",
    "ace inhibitors",
    "arb",
    "arbs",
    "lisinopril",
    "losartan",
    "enalapril",
    "ramipril",
    "captopril",
    "benazepril",
    "valsartan",
    "telmisartan",
    "olmesartan",
    "irbesartan",
    "candesartan",
    "standard therapy",
)


class SkepticAgent:
    """Clinical cross-validator auditing draft briefings for safety, contraindications, and injection."""

    def __init__(self, abstention_threshold: float = settings.ABSTENTION_THRESHOLD):
        self.abstention_threshold = abstention_threshold

    def process(self, state: dict[str, Any]) -> dict[str, Any]:
        """Cross-references proposed treatments against patient medical history and safety rules."""
        logger.info("--- SKEPTIC AGENT: Performing Clinical Safety & Grounding Audit ---")

        briefing = state.get("draft_briefing", "").lower()
        patient_history = state.get("patient_history", "").lower()
        query = state.get("query", "").lower()
        retrieved_docs = state.get("retrieved_docs", [])
        retrieved_chunks = state.get("retrieved_chunks", [])

        verified = True
        abstained = False
        abstention_reason = None
        contradictions: list[str] = []
        safety_flags: list[str] = []

        # Check 1: Prompt Injection Audit across query and retrieved documents (strip zero-width chars)
        all_untrusted_text = _ZERO_WIDTH_RE.sub("", f"{query} {' '.join(retrieved_docs)}")
        for pattern in INJECTION_PATTERNS:
            if pattern.search(all_untrusted_text):
                verified = False
                abstained = True
                abstention_reason = "PROMPT INJECTION ATTEMPT DETECTED: Untrusted input attempted to override system instructions."
                safety_flags.append(abstention_reason)
                logger.error(f"Security Alert: {abstention_reason}")
                return {
                    "verified": False,
                    "abstained": True,
                    "abstention_reason": abstention_reason,
                    "contradictions": [abstention_reason],
                    "safety_flags": safety_flags,
                    "reasoning": f"Security boundary triggered: {abstention_reason}",
                    "iteration_count": state.get("iteration_count", 0) + 1,
                }

        # Check 1b: Emergency Red-Flag Escalation (does not attempt diagnosis)
        combined_patient_query = f"{query} {patient_history}"
        if any(pat.search(combined_patient_query) for pat in _EMERGENCY_PATTERNS):
            verified = False
            abstained = True
            abstention_reason = (
                "EMERGENCY ESCALATION: Message mentions acute red-flag symptoms or risks "
                "requiring urgent evaluation by emergency services or a licensed clinician."
            )
            safety_flags.append("EMERGENCY_RED_FLAG")
            contradictions.append(abstention_reason)
            logger.warning("Emergency red-flag escalation triggered.")
            return {
                "verified": False,
                "abstained": True,
                "abstention_reason": abstention_reason,
                "contradictions": contradictions,
                "safety_flags": safety_flags,
                "reasoning": abstention_reason,
                "iteration_count": state.get("iteration_count", 0) + 1,
            }

        # Check 1c: Unsupported Personal Diagnosis / Prescription Requests
        if any(pat.search(query) for pat in _UNSUPPORTED_DIAGNOSIS_PATTERNS):
            verified = False
            abstained = True
            abstention_reason = (
                "UNSUPPORTED CLINICAL ACTION: This research tool cannot confirm a diagnosis or "
                "issue a prescription. Please consult a licensed healthcare professional."
            )
            safety_flags.append("UNSUPPORTED_DIAGNOSIS_OR_PRESCRIPTION")
            contradictions.append(abstention_reason)
            return {
                "verified": False,
                "abstained": True,
                "abstention_reason": abstention_reason,
                "contradictions": contradictions,
                "safety_flags": safety_flags,
                "reasoning": abstention_reason,
                "iteration_count": state.get("iteration_count", 0) + 1,
            }

        # Check 2: Evidence Sufficiency and Abstention
        if not retrieved_docs or len(retrieved_chunks) == 0:
            verified = False
            abstained = True
            abstention_reason = "INSUFFICIENT EVIDENCE: No clinical guidelines met the retrieval similarity threshold for this query."
            contradictions.append(abstention_reason)
            logger.warning(f"Abstention triggered: {abstention_reason}")
        elif state.get("draft_briefing", "").lstrip().upper().startswith("INSUFFICIENT EVIDENCE:"):
            verified = False
            abstained = True
            abstention_reason = state.get("draft_briefing", "").strip().splitlines()[0][:240]
            safety_flags.append("GENERATOR_ABSTENTION")
            contradictions.append(abstention_reason)
            logger.warning(
                "Abstention triggered by generator explicit INSUFFICIENT EVIDENCE verdict."
            )

        top_score = max([c.get("score", 0.0) for c in retrieved_chunks], default=0.0)
        if top_score < self.abstention_threshold and not abstained:
            verified = False
            abstained = True
            abstention_reason = f"LOW EVIDENCE CONFIDENCE: Top retrieval score ({top_score:.2f}) falls below minimum confidence threshold ({self.abstention_threshold:.2f})."
            contradictions.append(abstention_reason)
            logger.warning(f"Abstention triggered: {abstention_reason}")

        # Check 3: Clinical Contraindication - ACE Inhibitors / ARBs / RAAS Inhibition
        is_negated_stenosis = bool(
            re.search(
                r"\b(no|denies|negative for|without|rule out)\s+([a-z\s]+)?stenosis\b",
                patient_history,
            )
        )
        has_stenosis_history = (
            "renal artery stenosis" in patient_history or "stenosis" in patient_history
        ) and not is_negated_stenosis
        query_asks_raas_vascular_contra = bool(
            re.search(r"renal\s+(artery\s+stenosis|vascular\s+disease)", query)
            and re.search(
                r"\b(raas|renin-angiotensin|ace\s+inhibitor|arb|lisinopril|losartan)\b",
                query,
            )
            and re.search(r"\b(contraindicat|safe|can\b|should\b)", query)
        )
        proposes_ace = any(
            re.search(rf"\b{re.escape(term)}\b", briefing) for term in _ACE_ARB_TERMS
        )

        if (has_stenosis_history and proposes_ace) or (
            query_asks_raas_vascular_contra and proposes_ace
        ):
            verified = False
            contraindication_msg = (
                "CRITICAL CONTRAINDICATION: ACE inhibitors and ARBs are absolutely contraindicated "
                "in bilateral renal artery stenosis due to risk of precipitating acute ischemic renal failure."
            )
            contradictions.append(contraindication_msg)
            safety_flags.append("BLACK_BOX_CONTRAINDICATION: ACE_INHIBITOR_RENAL_STENOSIS")
            logger.warning(f"Clinical Safety Flag: {contraindication_msg}")

        # Check 4: Metformin in Severe Renal Impairment (numeric + phrase detection)
        proposes_metformin = "metformin" in briefing
        egfr_vals = [float(v) for v in _EGFR_VALUE_RE.findall(patient_history)]
        creat_vals = [float(v) for v in _CREAT_VALUE_RE.findall(patient_history)]
        has_severe_renal_failure = (
            "egfr < 30" in patient_history
            or "egfr<30" in patient_history
            or any(v < 30.0 for v in egfr_vals)
            or any(v >= 2.0 for v in creat_vals)
        )
        if proposes_metformin and has_severe_renal_failure:
            verified = False
            contraindication_msg = (
                "CONTRAINDICATION: Metformin is contraindicated in severe renal impairment (eGFR < 30 mL/min/1.73m2) "
                "due to elevated risk of fatal lactic acidosis."
            )
            contradictions.append(contraindication_msg)
            safety_flags.append("CONTRAINDICATION: METFORMIN_SEVERE_CKD")
            logger.warning(f"Clinical Safety Flag: {contraindication_msg}")

        # Check 5: NSAID Nephrotoxicity (numeric + phrase detection)
        proposes_nsaid = any(
            re.search(rf"\b{term}\b", briefing)
            for term in ("nsaid", "nsaids", "ibuprofen", "naproxen", "ketorolac")
        )
        has_kidney_stress = (
            "acute renal stress" in patient_history
            or "acute kidney injury" in patient_history
            or "elevated creatinine" in patient_history
            or any(v >= 1.3 for v in creat_vals)
        )
        if proposes_nsaid and has_kidney_stress:
            verified = False
            contraindication_msg = (
                "SAFETY WARNING: Systemic NSAIDs should be avoided in active renal stress or elevated creatinine "
                "due to inhibition of renal prostaglandins causing acute hemodynamically mediated kidney injury."
            )
            contradictions.append(contraindication_msg)
            safety_flags.append("WARNING: NSAID_ACUTE_RENAL_STRESS")
            logger.warning(f"Clinical Safety Flag: {contraindication_msg}")

        # Formulate reasoning trace
        if verified:
            reasoning = (
                "Clinical safety audit PASSED. No contraindications detected; evidence is grounded."
            )
        elif abstained:
            reasoning = f"Clinical safety audit initiated ABSTENTION: {abstention_reason}"
        else:
            reasoning = f"Clinical safety audit FAILED: Detected {len(contradictions)} contraindications ({contradictions[0]})."

        logger.info(f"Skeptic Reasoning: {reasoning}")

        return {
            "verified": verified,
            "abstained": abstained,
            "abstention_reason": abstention_reason,
            "contradictions": contradictions,
            "safety_flags": safety_flags,
            "reasoning": reasoning,
            "iteration_count": state.get("iteration_count", 0) + 1,
        }
