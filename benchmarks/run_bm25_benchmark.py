"""Reproducible BM25 retrieval benchmark: Legacy Naive vs Optimized Inverted Index.

Compares the pre-optimization BM25 implementation (re-tokenizes every document and
rebuilds term-frequency maps on every query) against the optimized BM25SearchIndex
(precomputed term frequencies, inverted posting lists, zero chunk mutation).

Reports:
- P50, P95, P99 latency (ms)
- Throughput (queries/sec)
- Peak memory allocation (tracemalloc)
- Exact numerical equivalence verification across queries
- Hardware / Python environment metadata

Usage:
    python benchmarks/run_bm25_benchmark.py [--sizes 6 100 500 1000] [--iterations 100] [--warmup 10]
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import statistics
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.rag.retriever import BM25SearchIndex
from app.rag.vector_store import DEFAULT_GUIDELINES, RetrievedChunk

REPORTS_DIR = ROOT_DIR / "benchmarks" / "reports"

TOKEN_RE = re.compile(r"\b[a-z0-9_\-\./%]{2,}\b")

BENCHMARK_QUERIES = [
    "ACE inhibitors diabetic nephropathy rising creatinine proteinuria",
    "bilateral renal artery stenosis contraindication acute shutdown",
    "SGLT2 inhibitors empagliflozin dapagliflozin CKD cardiovascular mortality",
    "metformin eGFR 30-44 lactic acidosis renal dosing adjustment",
    "JNC-8 hypertension blood pressure target 130/80 mmHg diabetes",
    "basal insulin glargine clearance hypoglycemia CKD stage 3b-5",
    "potassium hyperkalemia spironolactone mineralocorticoid antagonist",
    "pediatric appendectomy surgical technique",
]

SYNTHETIC_TOPICS = [
    ("hypertension", "lisinopril", "losartan", "amlodipine", "130/80 mmHg", "JNC-8"),
    ("diabetes", "metformin", "empagliflozin", "dapagliflozin", "HbA1c 7.0%", "ADA"),
    ("nephropathy", "creatinine", "eGFR 45 mL/min", "microalbuminuria", "UACR", "KDIGO"),
    ("anticoagulation", "apixaban", "warfarin", "rivaroxaban", "INR 2.5", "CHEST"),
    ("heart failure", "sacubitril", "valsartan", "carvedilol", "LVEF 35%", "AHA/ACC"),
    ("dyslipidemia", "atorvastatin", "rosuvastatin", "ezetimibe", "LDL < 70 mg/dL", "ESC"),
    ("thyroid", "levothyroxine", "TSH 4.5", "hypothyroidism", "free T4", "ATA"),
    ("respiratory", "albuterol", "budesonide", "tiotropium", "FEV1", "GOLD"),
]


class LegacyBM25SearchIndex:
    """Reference snapshot of the pre-optimization BM25 implementation (before commit)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_docs: List[RetrievedChunk] = []
        self.doc_lengths: List[int] = []
        self.avg_doc_len: float = 0.0
        self.doc_freqs: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\b[a-z0-9_\-\./%]{2,}\b", text.lower())

    def index_documents(self, documents: List[RetrievedChunk]) -> None:
        self.corpus_docs = documents
        total_docs = len(documents)
        if total_docs == 0:
            return
        self.doc_lengths = []
        self.doc_freqs = {}
        for doc in documents:
            tokens = self._tokenize(doc.text)
            self.doc_lengths.append(len(tokens))
            unique_terms: Set[str] = set(tokens)
            for term in unique_terms:
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1
        self.avg_doc_len = sum(self.doc_lengths) / max(1, total_docs)
        self.idf = {}
        for term, df in self.doc_freqs.items():
            val = math.log((total_docs - df + 0.5) / (df + 0.5) + 1.0)
            self.idf[term] = max(0.1, val)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[RetrievedChunk, float]]:
        if not self.corpus_docs:
            return []
        q_tokens = self._tokenize(query)
        if not q_tokens:
            return []
        max_query_idf = sum(self.idf.get(t, 0.5) for t in set(q_tokens))
        if max_query_idf <= 0:
            max_query_idf = 1.0
        norm_factor = max_query_idf * (self.k1 + 1.0)

        raw_scores: List[float] = [0.0] * len(self.corpus_docs)
        for i, doc in enumerate(self.corpus_docs):
            doc_len = self.doc_lengths[i]
            tokens = self._tokenize(doc.text)
            tf_map: Dict[str, int] = {}
            for t in tokens:
                tf_map[t] = tf_map.get(t, 0) + 1
            doc_score = 0.0
            for term in q_tokens:
                if term in tf_map:
                    tf = tf_map[term]
                    idf = self.idf.get(term, 0.5)
                    denom = tf + self.k1 * (
                        1.0 - self.b + self.b * (doc_len / max(1.0, self.avg_doc_len))
                    )
                    num = tf * (self.k1 + 1.0)
                    doc_score += idf * (num / denom)
            raw_scores[i] = doc_score

        scored: List[Tuple[RetrievedChunk, float]] = []
        for i, raw_s in enumerate(raw_scores):
            if raw_s > 0:
                normalized_score = min(1.0, round(raw_s / norm_factor, 4))
                scored.append((self.corpus_docs[i], normalized_score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


def build_synthetic_corpus(size: int) -> List[RetrievedChunk]:
    """Builds a deterministic synthetic clinical guideline corpus of exact length `size`."""
    chunks: List[RetrievedChunk] = []
    for g in DEFAULT_GUIDELINES:
        if len(chunks) >= size:
            break
        meta = g["metadata"]
        chunks.append(
            RetrievedChunk(
                chunk_id=g["id"],
                document_id=meta["document_id"],
                text=g["text"],
                score=1.0,
                source=meta["source"],
                page_number=meta["page_number"],
                section=meta["section"],
                metadata=meta,
            )
        )
    idx = 0
    while len(chunks) < size:
        topic, drug1, drug2, drug3, marker, org = SYNTHETIC_TOPICS[idx % len(SYNTHETIC_TOPICS)]
        text = (
            f"{org} Synthetic Practice Note #{idx}: Management of {topic} requires individualized "
            f"risk stratification using {marker}. First-line pharmacotherapy evaluates {drug1} "
            f"versus {drug2} with monitoring for adverse renal, hepatic, or electrolyte shifts. "
            f"Alternative escalation considers {drug3} when intolerance or contraindications occur. "
            f"Document baseline labs, medication reconciliation, follow-up interval {((idx % 12) + 1) * 2} weeks, "
            f"and patient education prior to dose titration. Synthetic record generated solely for "
            f"benchmarking retrieval throughput and memory behavior."
        )
        chunks.append(
            RetrievedChunk(
                chunk_id=f"synth_doc_{idx:04d}_c0",
                document_id=f"synth_doc_{idx:04d}",
                text=text,
                score=1.0,
                source=f"{org} Synthetic",
                page_number=(idx % 40) + 1,
                section=topic.title(),
                metadata={"document_id": f"synth_doc_{idx:04d}", "type": "Synthetic"},
            )
        )
        idx += 1
    return chunks


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    k = (len(values) - 1) * p
    f = int(k)
    c = min(f + 1, len(values) - 1)
    return round(values[f] + (k - f) * (values[c] - values[f]), 4)


def run_index_benchmark(
    index_cls: Any,
    corpus: List[RetrievedChunk],
    queries: List[str],
    iterations: int,
    warmup: int,
    top_k: int = 5,
) -> Tuple[Dict[str, Any], Dict[str, List[Tuple[str, float]]]]:
    """Indexes corpus and benchmarks search latency, throughput, and memory."""
    tracemalloc.start()
    t_idx0 = time.perf_counter()
    idx = index_cls()
    idx.index_documents(corpus)
    index_build_ms = (time.perf_counter() - t_idx0) * 1000.0
    _, index_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Warm-up
    for i in range(warmup):
        idx.search(queries[i % len(queries)], top_k=top_k)

    # Measurement
    tracemalloc.start()
    latencies_ms: List[float] = []
    t_total0 = time.perf_counter()
    for i in range(iterations):
        q = queries[i % len(queries)]
        t0 = time.perf_counter()
        idx.search(q, top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    total_sec = max(1e-6, time.perf_counter() - t_total0)
    _, search_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    latencies_ms.sort()

    # Capture canonical outputs for equivalence verification
    outputs = {q: [(c.chunk_id, s) for c, s in idx.search(q, top_k=top_k)] for q in queries}

    metrics = {
        "index_build_ms": round(index_build_ms, 3),
        "index_peak_kb": round(index_peak_bytes / 1024.0, 2),
        "search_peak_kb": round(search_peak_bytes / 1024.0, 2),
        "iterations": iterations,
        "warmup": warmup,
        "mean_ms": round(statistics.mean(latencies_ms), 4),
        "p50_ms": percentile(latencies_ms, 0.50),
        "p95_ms": percentile(latencies_ms, 0.95),
        "p99_ms": percentile(latencies_ms, 0.99),
        "throughput_qps": round(iterations / total_sec, 1),
    }
    return metrics, outputs


def verify_parity(
    legacy_out: Dict[str, List[Tuple[str, float]]],
    opt_out: Dict[str, List[Tuple[str, float]]],
) -> bool:
    """Verifies identical top-K scores and chunk rankings (ignoring equal-score tie ordering)."""
    for q, leg_list in legacy_out.items():
        opt_list = opt_out[q]
        if len(leg_list) != len(opt_list):
            return False
        leg_scores = [s for _, s in leg_list]
        opt_scores = [s for _, s in opt_list]
        if leg_scores != opt_scores:
            return False
        # Verify same set of chunk IDs when scores are unique at the cutoff
        leg_ids = {cid for cid, _ in leg_list}
        opt_ids = {cid for cid, _ in opt_list}
        if leg_ids != opt_ids:
            cutoff_score = leg_scores[-1] if leg_scores else None
            leg_above = {cid for cid, s in leg_list if s != cutoff_score}
            opt_above = {cid for cid, s in opt_list if s != cutoff_score}
            if leg_above != opt_above:
                return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="BM25 Legacy vs Optimized Benchmark")
    parser.add_argument("--sizes", type=int, nargs="+", default=[6, 100, 500, 1000])
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    print("\n" + "=" * 98)
    print("=== BM25 RETRIEVAL BENCHMARK: LEGACY NAIVE vs OPTIMIZED INVERTED INDEX ===")
    print(
        f"Python {platform.python_version()} | {platform.platform()} | CPU: {platform.processor()}"
    )
    print(f"Iterations: {args.iterations} | Warm-up: {args.warmup} | Top-K: {args.top_k}")
    print("=" * 98)
    print(
        f"{'Docs':>6} | {'Legacy p50':>10} | {'Opt p50':>9} | {'Legacy p95':>10} | "
        f"{'Opt p95':>9} | {'Speedup':>8} | {'Opt QPS':>10} | {'Parity':>6}"
    )
    print("-" * 98)

    for size in args.sizes:
        corpus = build_synthetic_corpus(size)
        legacy_metrics, legacy_out = run_index_benchmark(
            LegacyBM25SearchIndex,
            corpus,
            BENCHMARK_QUERIES,
            args.iterations,
            args.warmup,
            args.top_k,
        )
        opt_metrics, opt_out = run_index_benchmark(
            BM25SearchIndex, corpus, BENCHMARK_QUERIES, args.iterations, args.warmup, args.top_k
        )
        parity = verify_parity(legacy_out, opt_out)
        speedup = (
            round(legacy_metrics["p50_ms"] / opt_metrics["p50_ms"], 2)
            if opt_metrics["p50_ms"] > 0
            else 0.0
        )

        print(
            f"{size:>6} | {legacy_metrics['p50_ms']:>8.3f}ms | {opt_metrics['p50_ms']:>7.3f}ms | "
            f"{legacy_metrics['p95_ms']:>8.3f}ms | {opt_metrics['p95_ms']:>7.3f}ms | "
            f"{speedup:>7.1f}x | {opt_metrics['throughput_qps']:>10.1f} | "
            f"{'PASS' if parity else 'FAIL':>6}"
        )

        results.append(
            {
                "corpus_size": size,
                "legacy": legacy_metrics,
                "optimized": opt_metrics,
                "p50_speedup_x": speedup,
                "score_parity": parity,
            }
        )

    print("=" * 98 + "\n")

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "config": {
            "sizes": args.sizes,
            "iterations": args.iterations,
            "warmup": args.warmup,
            "top_k": args.top_k,
            "num_queries": len(BENCHMARK_QUERIES),
            "dataset_type": "default_guidelines + deterministic_synthetic_clinical_notes",
        },
        "results": results,
    }
    out_file = REPORTS_DIR / "bm25_benchmark_report.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved BM25 benchmark report to: {out_file}")


if __name__ == "__main__":
    main()
