"""Experimental comparison runner: Dense vs Linear Hybrid vs Dense-Gated Hybrid vs RRF.

Evaluates on BOTH:
1. Original 32-query golden dataset (medical_rag_golden_set.jsonl)
2. Held-out 16-query synthetic extended dataset (medical_rag_synthetic_extended.jsonl)

Clearly reports NDCG@5, Precision@5, Recall@5, MRR, In-Scope Hit Rate@5,
OOS Clean Abstention, OOS Retrieval Leakage, and Retrieval Decision Accuracy.

Usage:
    python -m evaluation.runners.compare_strategies
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.rag.retriever import MedicalRetriever
from app.rag.vector_store import VectorStoreManager
from evaluation.metrics.retrieval_metrics import evaluate_retrieval_batch

DATASETS = [
    ("golden_32", ROOT_DIR / "evaluation" / "datasets" / "medical_rag_golden_set.jsonl"),
    (
        "synthetic_ext_16",
        ROOT_DIR / "evaluation" / "datasets" / "medical_rag_synthetic_extended.jsonl",
    ),
]
REPORTS_DIR = ROOT_DIR / "evaluation" / "reports"

CONFIGS = [
    ("dense@0.22", "dense", 0.22, 0.0, False),
    ("hybrid_legacy_sw@0.22", "hybrid", 0.22, 0.0, False),
    ("hybrid_stopword@0.22", "hybrid", 0.22, 0.0, True),
    ("hybrid_stopword_dense>=0.42", "hybrid", 0.22, 0.42, True),
    ("rrf_stopword_dense>=0.42", "rrf", 0.22, 0.42, True),
]


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    vm = VectorStoreManager()
    if vm.count() == 0:
        vm.seed_initial_knowledge_base()

    all_results: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "embedding_model": vm.embedding_function.model_identifier,
        "datasets": {},
    }

    for ds_name, ds_path in DATASETS:
        ds = _load_jsonl(ds_path)
        print(
            f"\n=== {ds_name} ({len(ds)} queries, model={vm.embedding_function.model_identifier}) ==="
        )
        print(
            f"{'Strategy':<29} | {'P@5':>6} | {'R@5':>6} | {'NDCG@5':>6} | {'MRR':>6} | "
            f"{'InHit':>6} | {'OOS_Ab':>6} | {'OOS_Lk':>6} | {'DecAcc':>6} | {'ms':>6}"
        )
        print("-" * 112)

        ds_entries = []
        for label, strat, thresh, min_dense, rm_sw in CONFIGS:
            retriever = MedicalRetriever(
                vector_store=vm,
                retrieval_mode=strat,
                similarity_threshold=thresh,
                min_dense_score=min_dense,
                remove_stopwords=rm_sw,
            )
            preds = []
            t0 = time.perf_counter()
            for item in ds:
                res = retriever.retrieve_with_diagnostics(item["question"], top_k=5, strategy=strat)
                preds.append(
                    {
                        "expected_doc_ids": item["expected_doc_ids"],
                        "retrieved_doc_ids": [c.document_id for c in res.chunks],
                    }
                )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            m = evaluate_retrieval_batch(preds, k_values=[5])
            print(
                f"{label:<29} | {m['precision@5']:>6.4f} | {m['recall@5']:>6.4f} | "
                f"{m['ndcg@5']:>6.4f} | {m['mrr']:>6.4f} | {m['in_scope_hit_rate@5']:>6.4f} | "
                f"{m['oos_clean_abstention@5']:>6.4f} | {m['oos_leakage@5']:>6.4f} | "
                f"{m['retrieval_decision_accuracy@5']:>6.4f} | {elapsed_ms:>6.1f}"
            )
            ds_entries.append(
                {
                    "label": label,
                    "strategy": strat,
                    "similarity_threshold": thresh,
                    "min_dense_score": min_dense,
                    "remove_stopwords": rm_sw,
                    "elapsed_ms": elapsed_ms,
                    "metrics": m,
                }
            )
        all_results["datasets"][ds_name] = ds_entries

    out_path = REPORTS_DIR / "strategy_comparison_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved strategy comparison report to: {out_path}")


if __name__ == "__main__":
    main()
