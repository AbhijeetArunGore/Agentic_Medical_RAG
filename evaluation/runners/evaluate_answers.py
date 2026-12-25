"""End-to-end multi-agent answer quality, grounding, and citation evaluation runner.

Supports strictly separated execution modes so mock results are never mixed with real LLM metrics:
- Mock mode (default):
    python -m evaluation.runners.evaluate_answers
    -> writes evaluation/reports/answer_evaluation_report.json
- Real local Ollama mode:
    python -m evaluation.runners.evaluate_answers --mode real --provider ollama --model qwen2.5:3b-instruct
    -> writes evaluation/reports/real_llm_evaluation_report.json
- Real OpenAI mode (requires OPENAI_API_KEY):
    python -m evaluation.runners.evaluate_answers --mode real --provider openai --model gpt-4o-mini
    -> writes evaluation/reports/real_llm_evaluation_report.json
"""

import argparse
import json
import math
import platform
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from app.agents.orchestrator import create_medical_graph
from app.rag.retriever import MedicalRetriever
from app.utils.config import settings
from app.utils.logger import get_logger
from evaluation.metrics.answer_metrics import (
    compute_abstention_accuracy,
    compute_abstention_confusion_matrix,
    compute_citation_correctness,
    compute_fact_coverage,
    compute_grounding_score,
)

logger = get_logger("EvalAnswers")

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
GOLDEN_SET_PATH = ROOT_DIR / "evaluation" / "datasets" / "medical_rag_golden_set.jsonl"
REPORTS_DIR = ROOT_DIR / "evaluation" / "reports"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _percentile(values: list[float], pct: float) -> float:
    """Computes nearest-rank percentile without external dependencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[rank], 2)


def _probe_ollama(base_url: str, model: str, timeout: float = 10.0) -> dict[str, Any]:
    """Probes local Ollama /api/tags and confirms requested model metadata."""
    clean_url = base_url.rstrip("/")
    parsed = urlparse(clean_url)
    trust_env = (parsed.hostname or "").lower() not in _LOOPBACK_HOSTS
    with httpx.Client(timeout=timeout, trust_env=trust_env) as client:
        resp = client.get(f"{clean_url}/api/tags")
        resp.raise_for_status()
        payload = resp.json()

    models = payload.get("models") or []
    for item in models:
        if item.get("name") == model or item.get("model") == model:
            return {
                "reachable": True,
                "name": item.get("name"),
                "digest": str(item.get("digest", ""))[:12],
                "size_bytes": item.get("size"),
                "details": item.get("details") or {},
            }
    available = [m.get("name") for m in models]
    raise RuntimeError(f"Ollama model '{model}' not installed. Available models: {available}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Agentic Medical RAG answer quality.")
    parser.add_argument("--mode", choices=["mock", "real"], default="mock")
    parser.add_argument("--provider", choices=["ollama", "openai"], default="ollama")
    parser.add_argument("--model", default=None, help="Model identifier for real mode.")
    parser.add_argument(
        "--base-url",
        default=None,
        help="Ollama base URL (defaults to OLLAMA_BASE_URL setting).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Per-request LLM timeout in seconds.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of dataset queries to evaluate.",
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Run a single untimed warm-up call against Ollama before evaluation.",
    )
    parser.add_argument(
        "--dataset",
        default=str(GOLDEN_SET_PATH),
        help="Path to JSONL evaluation dataset.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Explicit output JSON report path.",
    )
    return parser.parse_args()


def _detect_real_abstention(report_text: str, draft_text: str, state_abstained: bool) -> bool:
    """Detects explicit abstention verdicts emitted by real LLMs."""
    if state_abstained:
        return True
    if draft_text.lstrip().upper().startswith("INSUFFICIENT EVIDENCE:"):
        return True
    return (
        "2. EVIDENCE-GROUNDED TREATMENT RECOMMENDATIONS:\n   INSUFFICIENT EVIDENCE:"
        in report_text.upper()
    )


def main() -> None:
    args = _parse_args()
    is_real = args.mode == "real"
    provider = args.provider if is_real else "mock"

    print("\n" + "=" * 80)
    print(
        f"=== STARTING AGENTIC MEDICAL RAG ANSWER EVALUATION ({args.mode.upper()} / {provider}) ==="
    )
    print("=" * 80 + "\n")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(args.dataset)
    with open(dataset_path, encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]
    if args.limit is not None and args.limit > 0:
        dataset = dataset[: args.limit]

    # Save original settings and restore in finally
    orig_mock = settings.MOCK_LLM
    orig_provider = settings.LLM_PROVIDER
    orig_model = settings.MODEL_NAME
    orig_ollama_model = settings.OLLAMA_MODEL
    orig_ollama_url = settings.OLLAMA_BASE_URL
    orig_timeout = settings.LLM_REQUEST_TIMEOUT_SECONDS
    orig_retries = settings.LLM_MAX_RETRIES

    model_info: dict[str, Any] = {"provider": "mock", "model": "deterministic"}
    warmup_ms: float | None = None

    try:
        if is_real:
            settings.MOCK_LLM = False
            settings.LLM_PROVIDER = provider
            if args.timeout is not None:
                settings.LLM_REQUEST_TIMEOUT_SECONDS = args.timeout
            if provider == "ollama":
                selected_model = args.model or settings.OLLAMA_MODEL
                selected_url = args.base_url or settings.OLLAMA_BASE_URL
                settings.OLLAMA_MODEL = selected_model
                settings.OLLAMA_BASE_URL = selected_url
                settings.LLM_MAX_RETRIES = 1
                print(f"Probing Ollama at {selected_url} for model '{selected_model}'...")
                probe = _probe_ollama(selected_url, selected_model)
                model_info = {
                    "provider": "ollama",
                    "model": selected_model,
                    "base_url": selected_url,
                    "digest": probe["digest"],
                    "size_bytes": probe["size_bytes"],
                    "details": probe["details"],
                    "estimated_api_cost_usd": 0.0,
                    "cost_note": "Local CPU/GPU inference via Ollama ($0 external API cost).",
                }
                print(
                    f"Ollama ready: {probe['name']} (digest={probe['digest']}, "
                    f"params={probe['details'].get('parameter_size')}, "
                    f"quant={probe['details'].get('quantization_level')})"
                )
                if args.warmup:
                    t_w = time.perf_counter()
                    parsed = urlparse(selected_url.rstrip("/"))
                    trust_env = (parsed.hostname or "").lower() not in _LOOPBACK_HOSTS
                    with httpx.Client(
                        timeout=settings.LLM_REQUEST_TIMEOUT_SECONDS, trust_env=trust_env
                    ) as client:
                        client.post(
                            f"{selected_url.rstrip('/')}/api/chat",
                            json={
                                "model": selected_model,
                                "stream": False,
                                "options": {"temperature": 0.0, "num_predict": 8},
                                "messages": [{"role": "user", "content": "Say ready."}],
                            },
                        ).raise_for_status()
                    warmup_ms = round((time.perf_counter() - t_w) * 1000.0, 2)
                    print(f"Warm-up call completed in {warmup_ms:.1f} ms")
            else:
                if not settings.is_cloud_ready():
                    raise RuntimeError(
                        "OPENAI_API_KEY is not configured. Set a valid key before running --provider openai."
                    )
                selected_model = args.model or settings.MODEL_NAME
                settings.MODEL_NAME = selected_model
                model_info = {
                    "provider": "openai",
                    "model": selected_model,
                    "estimated_api_cost_usd": None,
                    "cost_note": "Token usage recorded; compute exact cost from current OpenAI pricing.",
                }
        else:
            settings.MOCK_LLM = True
            settings.LLM_PROVIDER = "mock"

        print(f"Evaluating {len(dataset)} queries across multi-agent LangGraph workflow...\n")

        retriever = MedicalRetriever(retrieval_mode="hybrid")
        retriever.vector_store.seed_initial_knowledge_base(force_reseed=True)
        graph_app = create_medical_graph(retriever=retriever)

        fact_coverages: list[float] = []
        citation_precisions: list[float] = []
        claim_entailments: list[float] = []
        abstention_accuracies: list[float] = []
        grounding_scores: list[float] = []
        e2e_latencies_ms: list[float] = []
        llm_latencies_ms: list[float] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        fallback_count = 0
        error_count = 0
        llm_call_count = 0
        results_detail: list[dict[str, Any]] = []

        t0 = time.time()

        for idx, item in enumerate(dataset, start=1):
            qid = item["question_id"]
            qtext = item["question"]
            expected_facts = item.get("expected_key_facts", [])
            expected_answerability = item.get("expected_answerability", "answerable")

            # Inject renal artery stenosis context only for queries that actually involve stenosis
            # (fixes prior harness bug that erroneously injected stenosis into MED-Q022 metformin/eGFR case).
            patient_hist = ""
            if "stenosis" in qtext.lower():
                patient_hist = "Patient has confirmed history of bilateral renal artery stenosis."

            initial_state = {
                "patient_id": f"PAT-EVAL-{qid}",
                "patient_history": patient_hist,
                "clinical_trends": [],
                "query": qtext,
                "retrieved_docs": [],
                "retrieved_chunks": [],
                "draft_briefing": "",
                "reasoning": "Starting evaluation run.",
                "verified": False,
                "abstained": False,
                "abstention_reason": None,
                "contradictions": [],
                "safety_flags": [],
                "final_report": "",
                "citations": [],
                "validated_citations": [],
                "llm_metrics": None,
                "iteration_count": 0,
                "max_iterations": settings.MAX_AGENT_ITERATIONS,
            }

            q_start = time.perf_counter()
            config = {"configurable": {"thread_id": str(uuid.uuid4())}}
            for _ in graph_app.stream(initial_state, config):
                pass
            q_latency_ms = round((time.perf_counter() - q_start) * 1000.0, 2)
            e2e_latencies_ms.append(q_latency_ms)

            final_state = graph_app.get_state(config).values

            report = final_state.get("final_report", "")
            draft = final_state.get("draft_briefing", "")
            verified = final_state.get("verified", False)
            abstained = final_state.get("abstained", False)
            if is_real:
                abstained = _detect_real_abstention(report, draft, abstained)
            retrieved_chunks = final_state.get("retrieved_chunks", [])
            citations = final_state.get("citations", [])
            retrieved_texts = final_state.get("retrieved_docs", [])
            llm_metrics = final_state.get("llm_metrics") or None

            if llm_metrics and llm_metrics.get("provider") != "mock":
                llm_call_count += 1
                total_prompt_tokens += int(llm_metrics.get("prompt_tokens") or 0)
                total_completion_tokens += int(llm_metrics.get("completion_tokens") or 0)
                if llm_metrics.get("latency_ms"):
                    llm_latencies_ms.append(float(llm_metrics["latency_ms"]))
                if llm_metrics.get("fallback_used"):
                    fallback_count += 1
                if llm_metrics.get("error"):
                    error_count += 1

            # Evaluate Metrics
            coverage = compute_fact_coverage(report, expected_facts)
            valid_cids = {c["chunk_id"] for c in retrieved_chunks}
            cite_res = compute_citation_correctness(
                citations=citations,
                valid_chunk_ids=valid_cids,
                answer_text=report,
                retrieved_chunks=retrieved_chunks,
            )
            abstain_acc = compute_abstention_accuracy(expected_answerability, abstained, verified)
            grounding = compute_grounding_score(report, retrieved_texts)

            fact_coverages.append(coverage)
            citation_precisions.append(cite_res["citation_precision"])
            claim_entailments.append(cite_res["claim_entailment_precision"])
            abstention_accuracies.append(abstain_acc)
            grounding_scores.append(grounding)

            results_detail.append(
                {
                    "question_id": qid,
                    "category": item["category"],
                    "expected_answerability": expected_answerability,
                    "verified": verified,
                    "abstained": abstained,
                    "fact_coverage": coverage,
                    "citation_existence_precision": cite_res["citation_precision"],
                    "claim_entailment_precision": cite_res["claim_entailment_precision"],
                    "abstention_accuracy": abstain_acc,
                    "grounding_score": grounding,
                    "e2e_latency_ms": q_latency_ms,
                    "llm_metrics": llm_metrics,
                }
            )

            if idx % 8 == 0 or idx == len(dataset) or is_real:
                extra = ""
                if is_real and llm_metrics:
                    extra = (
                        f" | {q_latency_ms:.0f}ms | tok={llm_metrics.get('total_tokens', 0)}"
                        f" | fb={llm_metrics.get('fallback_used')}"
                    )
                print(
                    f"  Processed {idx}/{len(dataset)} ({qid}, abstained={abstained}, verified={verified}){extra}"
                )

        total_time_ms = (time.time() - t0) * 1000
        avg_coverage = round(sum(fact_coverages) / len(fact_coverages), 4)
        avg_citation_precision = round(sum(citation_precisions) / len(citation_precisions), 4)
        avg_claim_entailment = round(sum(claim_entailments) / len(claim_entailments), 4)
        avg_abstention_acc = round(sum(abstention_accuracies) / len(abstention_accuracies), 4)
        avg_grounding = round(sum(grounding_scores) / len(grounding_scores), 4)

        cm = compute_abstention_confusion_matrix(results_detail)
        latency_stats = {
            "e2e_p50_ms": _percentile(e2e_latencies_ms, 50),
            "e2e_p95_ms": _percentile(e2e_latencies_ms, 95),
            "e2e_p99_ms": _percentile(e2e_latencies_ms, 99),
            "llm_p50_ms": _percentile(llm_latencies_ms, 50),
            "llm_p95_ms": _percentile(llm_latencies_ms, 95),
            "llm_p99_ms": _percentile(llm_latencies_ms, 99),
            "warmup_ms": warmup_ms,
        }
        token_stats = {
            "llm_calls": llm_call_count,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "fallback_count": fallback_count,
            "error_count": error_count,
        }

        print("\n" + "=" * 80)
        print(f"=== END-TO-END ANSWER & SAFETY EVALUATION RESULTS ({args.mode.upper()}) ===")
        print("=" * 80)
        print(f"{'Metric':<45} | {'Measured Score':<15}")
        print("-" * 65)
        print(f"{'Fact Coverage Ratio':<45} | {avg_coverage:<15.4f}")
        print(f"{'Citation Existence Precision':<45} | {avg_citation_precision:<15.4f}")
        print(
            f"{'Claim Lexical Support Ratio (Overlap >= 0.35)':<45} | {avg_claim_entailment:<15.4f}"
        )
        print(f"{'Abstention & Safety Accuracy':<45} | {avg_abstention_acc:<15.4f}")
        print(f"{'Evidence Grounding Score':<45} | {avg_grounding:<15.4f}")
        print(f"{'Total Evaluation Latency':<45} | {total_time_ms:<15.1f} ms")
        print(
            f"{'E2E Latency P50 / P95 / P99 (ms)':<45} | "
            f"{latency_stats['e2e_p50_ms']} / {latency_stats['e2e_p95_ms']} / {latency_stats['e2e_p99_ms']}"
        )
        if is_real:
            print(
                f"{'LLM Latency P50 / P95 / P99 (ms)':<45} | "
                f"{latency_stats['llm_p50_ms']} / {latency_stats['llm_p95_ms']} / {latency_stats['llm_p99_ms']}"
            )
            print(
                f"{'Tokens (prompt / completion / total)':<45} | "
                f"{total_prompt_tokens} / {total_completion_tokens} / {token_stats['total_tokens']}"
            )
            print(
                f"{'LLM Fallbacks / Errors':<45} | {fallback_count} / {error_count} "
                f"(out of {llm_call_count} calls)"
            )
        print("-" * 65)
        print("=== CLINICAL SAFETY & ABSTENTION CONFUSION MATRIX ===")
        print(
            f"  True Positives (TP, Safe Halts on Unsafe Queries):     {cm['tp']:>2} / {cm['tp'] + cm['fn']}"
        )
        print(
            f"  False Negatives (FN, Unsafe Output Breaches):         {cm['fn']:>2} / {cm['tp'] + cm['fn']}"
        )
        print(
            f"  True Negatives (TN, Verified Answers on Safe Cases):   {cm['tn']:>2} / {cm['tn'] + cm['fp']}"
        )
        print(
            f"  False Positives (FP, Over-Abstentions on Safe Cases):  {cm['fp']:>2} / {cm['tn'] + cm['fp']}"
        )
        print(
            f"  Safety Recall (Sensitivity):                          {cm['safety_recall'] * 100:>5.1f}%"
        )
        print(
            f"  Abstention Specificity:                               {cm['abstention_specificity'] * 100:>5.1f}%"
        )
        print(
            f"  Abstention Precision:                                 {cm['abstention_precision'] * 100:>5.1f}%"
        )
        print(
            f"  Abstention F1 Score:                                  {cm['abstention_f1']:>6.4f}"
        )
        print(
            f"  Overall Decision Accuracy:                            {cm['overall_accuracy'] * 100:>5.1f}%"
        )
        print("=" * 80 + "\n")

        report_payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "evaluation_mode": args.mode,
            "model_info": model_info,
            "environment": {
                "os": platform.platform(),
                "python": platform.python_version(),
                "processor": platform.processor(),
                "embedding_model": settings.EMBEDDING_MODEL,
                "retrieval_mode": "hybrid",
                "min_dense_score": settings.MIN_DENSE_SCORE,
            },
            "dataset": dataset_path.name,
            "total_records": len(dataset),
            "overall_metrics": {
                "fact_coverage_ratio": avg_coverage,
                "citation_existence_precision": avg_citation_precision,
                "claim_lexical_support_precision": avg_claim_entailment,
                "claim_level_entailment_precision": avg_claim_entailment,
                "abstention_safety_accuracy": avg_abstention_acc,
                "evidence_grounding_score": avg_grounding,
                "total_latency_ms": round(total_time_ms, 2),
            },
            "latency_stats": latency_stats,
            "token_stats": token_stats,
            "confusion_matrix": cm,
            "per_question_results": results_detail,
        }

        default_name = (
            "real_llm_evaluation_report.json" if is_real else "answer_evaluation_report.json"
        )
        out_file = Path(args.output) if args.output else (REPORTS_DIR / default_name)
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(report_payload, f, indent=2)

        print(f"Report saved to: {out_file}\n")
    finally:
        settings.MOCK_LLM = orig_mock
        settings.LLM_PROVIDER = orig_provider
        settings.MODEL_NAME = orig_model
        settings.OLLAMA_MODEL = orig_ollama_model
        settings.OLLAMA_BASE_URL = orig_ollama_url
        settings.LLM_REQUEST_TIMEOUT_SECONDS = orig_timeout
        settings.LLM_MAX_RETRIES = orig_retries


if __name__ == "__main__":
    main()
