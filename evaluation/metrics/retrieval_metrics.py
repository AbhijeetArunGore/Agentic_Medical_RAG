"""Information Retrieval Evaluation Metrics for Medical RAG.

Architectural Mechanics:
- Precision@K: Fraction of top-K retrieved documents that are relevant.
- Recall@K: Fraction of total known relevant documents successfully retrieved in top-K.
- Hit Rate@K: Binary indicator (1.0 or 0.0) whether at least one relevant document was retrieved in top-K.
- Reciprocal Rank (RR): Reciprocal of the rank (1/rank) of the first relevant document retrieved.
- Average Precision (AP): Area under the precision-recall curve across relevant positions.
- Correct handling of zero-relevant documents (e.g., out-of-scope/unanswerable queries).
"""

import math
from typing import Any


def compute_ndcg_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    """Calculate binary Normalized Discounted Cumulative Gain (NDCG@K).

    For out-of-scope queries (empty relevant_doc_ids): 1.0 if top-K is empty, else 0.0.
    """
    if k <= 0:
        return 0.0
    top_k = retrieved_doc_ids[:k]
    if not relevant_doc_ids:
        return 1.0 if len(top_k) == 0 else 0.0

    dcg = 0.0
    seen: set[str] = set()
    for rank, doc in enumerate(top_k, start=1):
        if doc in relevant_doc_ids and doc not in seen:
            seen.add(doc)
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant_doc_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def compute_precision_at_k(
    retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int
) -> float:
    """Calculate Precision@K: (relevant items in top K) / K.

    If relevant_doc_ids is empty:
        - If retrieved_doc_ids[:k] is empty (correct abstention / 0 docs returned): returns 1.0
        - If system retrieved non-empty docs when 0 were expected: returns 0.0
    """
    if k <= 0:
        return 0.0

    top_k = retrieved_doc_ids[:k]
    if not relevant_doc_ids:
        # Correctly retrieved nothing when nothing is relevant
        return 1.0 if len(top_k) == 0 else 0.0

    relevant_retrieved = sum(1 for doc in top_k if doc in relevant_doc_ids)
    return relevant_retrieved / float(k)


def compute_recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    """Calculate Recall@K: (relevant items in top K) / (total relevant items).

    If relevant_doc_ids is empty:
        - If retrieved_doc_ids[:k] is empty: returns 1.0 (perfect recall of 0 needed docs)
        - If system retrieved docs: returns 0.0
    """
    if not relevant_doc_ids:
        return 1.0 if len(retrieved_doc_ids[:k]) == 0 else 0.0

    top_k = retrieved_doc_ids[:k]
    relevant_retrieved = sum(1 for doc in top_k if doc in relevant_doc_ids)
    return relevant_retrieved / float(len(relevant_doc_ids))


def compute_hit_rate_at_k(
    retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int
) -> float:
    """Calculate conventional Hit Rate@K: 1.0 if at least one relevant document is in top K, else 0.0.

    Note: Conventional Hit Rate requires relevant_doc_ids to be non-empty. For queries with
    no relevant documents (out of scope), this returns 0.0 because no relevant document exists
    to be hit. To reward clean abstention on out-of-scope queries, see
    compute_retrieval_decision_accuracy_at_k.
    """
    if not relevant_doc_ids:
        return 0.0

    top_k = retrieved_doc_ids[:k]
    for doc in top_k:
        if doc in relevant_doc_ids:
            return 1.0
    return 0.0


def compute_retrieval_decision_accuracy_at_k(
    retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int
) -> float:
    """Calculate Retrieval Decision Accuracy@K:
    - In-scope query (relevant_doc_ids non-empty): 1.0 if >=1 relevant document in top K, else 0.0.
    - Out-of-scope query (relevant_doc_ids empty): 1.0 if top K is empty (clean abstention), else 0.0.
    """
    if not relevant_doc_ids:
        return 1.0 if len(retrieved_doc_ids[:k]) == 0 else 0.0

    top_k = retrieved_doc_ids[:k]
    for doc in top_k:
        if doc in relevant_doc_ids:
            return 1.0
    return 0.0


def compute_reciprocal_rank(retrieved_doc_ids: list[str], relevant_doc_ids: set[str]) -> float:
    """Calculate Reciprocal Rank (RR): 1 / rank of first relevant item (1-indexed).

    Returns 0.0 if no relevant items are retrieved.
    For zero-relevant ground truth: returns 1.0 if no items returned, else 0.0.
    """
    if not relevant_doc_ids:
        return 1.0 if len(retrieved_doc_ids) == 0 else 0.0

    for rank, doc in enumerate(retrieved_doc_ids, start=1):
        if doc in relevant_doc_ids:
            return 1.0 / float(rank)
    return 0.0


def compute_average_precision(
    retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int = 10
) -> float:
    """Calculate Average Precision (AP@K) across retrieved documents."""
    if not relevant_doc_ids:
        return 1.0 if len(retrieved_doc_ids[:k]) == 0 else 0.0

    top_k = retrieved_doc_ids[:k]
    num_relevant = 0
    precision_sum = 0.0

    for i, doc in enumerate(top_k, start=1):
        if doc in relevant_doc_ids:
            num_relevant += 1
            precision_sum += num_relevant / float(i)

    if num_relevant == 0:
        return 0.0
    return precision_sum / float(min(len(relevant_doc_ids), k))


def evaluate_retrieval_batch(
    predictions: list[dict[str, Any]],
    k_values: list[int] | None = None,
) -> dict[str, float]:
    """Computes Mean Precision@K, Recall@K, Hit Rate@K, MRR, and MAP over a batch of queries."""
    if not predictions:
        return {}
    if k_values is None:
        k_values = [1, 3, 5]

    total_queries = len(predictions)
    mrr_sum = 0.0
    map_sum = 0.0
    precisions_sum = dict.fromkeys(k_values, 0.0)
    recalls_sum = dict.fromkeys(k_values, 0.0)
    ndcgs_sum = dict.fromkeys(k_values, 0.0)
    retrieval_decision_acc_sum = dict.fromkeys(k_values, 0.0)

    in_scope_count = sum(1 for item in predictions if item["expected_doc_ids"])
    oos_count = total_queries - in_scope_count

    in_scope_hits = dict.fromkeys(k_values, 0)
    oos_clean_abstentions = dict.fromkeys(k_values, 0)
    oos_leakages = dict.fromkeys(k_values, 0)

    for item in predictions:
        retrieved = item["retrieved_doc_ids"]
        relevant = set(item["expected_doc_ids"])

        mrr_sum += compute_reciprocal_rank(retrieved, relevant)
        map_sum += compute_average_precision(retrieved, relevant, k=max(k_values))

        for k in k_values:
            precisions_sum[k] += compute_precision_at_k(retrieved, relevant, k)
            recalls_sum[k] += compute_recall_at_k(retrieved, relevant, k)
            ndcgs_sum[k] += compute_ndcg_at_k(retrieved, relevant, k)
            hit = compute_hit_rate_at_k(retrieved, relevant, k)
            decision_acc = compute_retrieval_decision_accuracy_at_k(retrieved, relevant, k)
            retrieval_decision_acc_sum[k] += decision_acc

            if relevant:
                if hit == 1.0:
                    in_scope_hits[k] += 1
            else:
                if len(retrieved[:k]) == 0:
                    oos_clean_abstentions[k] += 1
                else:
                    oos_leakages[k] += 1

    results: dict[str, float] = {
        "mrr": round(mrr_sum / total_queries, 4),
        "map": round(map_sum / total_queries, 4),
        "total_queries": total_queries,
        "in_scope_queries": in_scope_count,
        "out_of_scope_queries": oos_count,
    }

    for k in k_values:
        results[f"precision@{k}"] = round(precisions_sum[k] / total_queries, 4)
        results[f"recall@{k}"] = round(recalls_sum[k] / total_queries, 4)
        results[f"ndcg@{k}"] = round(ndcgs_sum[k] / total_queries, 4)
        results[f"retrieval_decision_accuracy@{k}"] = round(
            retrieval_decision_acc_sum[k] / total_queries, 4
        )
        if in_scope_count > 0:
            results[f"in_scope_hit_rate@{k}"] = round(in_scope_hits[k] / in_scope_count, 4)
            # Conventional Hit Rate@K is evaluated strictly across in-scope queries with ground truth
            results[f"hit_rate@{k}"] = round(in_scope_hits[k] / in_scope_count, 4)
        else:
            results[f"hit_rate@{k}"] = 0.0
        if oos_count > 0:
            results[f"oos_clean_abstention@{k}"] = round(oos_clean_abstentions[k] / oos_count, 4)
            results[f"oos_leakage@{k}"] = round(oos_leakages[k] / oos_count, 4)

    return results
