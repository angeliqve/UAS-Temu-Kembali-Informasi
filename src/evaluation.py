"""Information Retrieval evaluation metrics: Precision@k, Recall@k, AP, MAP, and MRR."""

from __future__ import annotations

from typing import Callable

def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Compute Precision@k."""
    if k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / k

def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Compute Recall@k."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / len(relevant_ids)

def average_precision(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Compute Average Precision (AP) for a single query."""
    if not relevant_ids or not retrieved_ids:
        return 0.0
    hits = 0
    sum_precisions = 0.0
    for idx, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            hits += 1
            sum_precisions += hits / idx
    return sum_precisions / len(relevant_ids)

def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Compute Reciprocal Rank (RR) for a single query."""
    for idx, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / idx
    return 0.0

def evaluate_queries(
    queries: list[dict[str, str]],
    judgments: dict[str, set[str]],
    retriever_fn: Callable[[str, int], list[str]],
    eval_depth: int = 10,
) -> dict[str, object]:
    """Evaluate a retriever across all test queries and compute macro averages."""
    per_query: list[dict[str, object]] = []

    for item in queries:
        qid = str(item["query_id"])
        qtext = item["query"]
        rel_ids = judgments.get(qid, set())
        retrieved = retriever_fn(qtext, eval_depth)

        p5 = precision_at_k(retrieved, rel_ids, 5)
        p10 = precision_at_k(retrieved, rel_ids, 10)
        r10 = recall_at_k(retrieved, rel_ids, 10)
        ap = average_precision(retrieved, rel_ids)
        rr = reciprocal_rank(retrieved, rel_ids)

        per_query.append(
            {
                "query_id": qid,
                "query": qtext,
                "num_relevant": len(rel_ids),
                "num_retrieved": len(retrieved),
                "P@5": round(p5, 4),
                "P@10": round(p10, 4),
                "R@10": round(r10, 4),
                "AP": round(ap, 4),
                "RR": round(rr, 4),
                "retrieved_ids": retrieved,
            }
        )

    count = len(per_query) or 1
    summary = {
        "Mean_P@5": round(sum(float(r["P@5"]) for r in per_query) / count, 4),
        "Mean_P@10": round(sum(float(r["P@10"]) for r in per_query) / count, 4),
        "Mean_R@10": round(sum(float(r["R@10"]) for r in per_query) / count, 4),
        "MAP": round(sum(float(r["AP"]) for r in per_query) / count, 4),
        "MRR": round(sum(float(r["RR"]) for r in per_query) / count, 4),
    }
    return {"summary": summary, "per_query": per_query}
