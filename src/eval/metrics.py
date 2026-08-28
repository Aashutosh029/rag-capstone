"""
src/eval/metrics.py

Pure retrieval-quality metrics: Recall@K, Mean Reciprocal Rank (via
reciprocal_rank per query), and nDCG@K.

Relevance judgment for this project is file-level (see DECISIONS.md):
a retrieved chunk counts as relevant if its filepath matches the
QA pair's source_file. These functions are agnostic to that choice —
they just take ordered lists of retrieved identifiers and a set of
relevant identifiers.
"""

import math


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """
    Fraction of relevant items found within the top-k retrieved items.

    retrieved: ordered list of identifiers (e.g. filepaths), best-first
    relevant: set of identifiers considered relevant for this query
    k: cutoff rank

    Returns 0.0 if `relevant` is empty (undefined case, treated as no signal).
    """
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """
    1 / rank of the first relevant item in `retrieved` (1-indexed).
    Returns 0.0 if no relevant item appears at all.

    Average this across queries to get MRR.
    """
    for idx, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / idx
    return 0.0


def dcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """
    Discounted Cumulative Gain at k, binary relevance (1 if in `relevant`, else 0).
    """
    dcg = 0.0
    for idx, item in enumerate(retrieved[:k], start=1):
        rel = 1.0 if item in relevant else 0.0
        if rel:
            dcg += rel / math.log2(idx + 1)
    return dcg


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """
    Normalized DCG at k. Ideal DCG assumes all relevant items are ranked
    first, capped at k positions and at len(relevant) — standard binary-
    relevance nDCG.

    Returns 0.0 if `relevant` is empty.
    """
    if not relevant:
        return 0.0
    actual = dcg_at_k(retrieved, relevant, k)
    ideal_hits = min(len(relevant), k)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    if ideal == 0.0:
        return 0.0
    return actual / ideal


def evaluate_retrieval(
    per_query_results: list[dict],
    k: int,
) -> dict:
    """
    Aggregate metrics across all queries.

    per_query_results: list of dicts, each with:
        - "retrieved": list[str]  (ordered filepaths, best-first)
        - "relevant": set[str]    (relevant filepaths for this query)

    Returns dict of mean Recall@k, MRR, nDCG@k across all queries,
    plus the raw per-query scores for later inspection/debugging.
    """
    recalls, rrs, ndcgs = [], [], []
    per_query_scores = []

    for row in per_query_results:
        retrieved = row["retrieved"]
        relevant = row["relevant"]

        r = recall_at_k(retrieved, relevant, k)
        rr = reciprocal_rank(retrieved, relevant)
        n = ndcg_at_k(retrieved, relevant, k)

        recalls.append(r)
        rrs.append(rr)
        ndcgs.append(n)
        per_query_scores.append({
            "recall_at_k": r,
            "reciprocal_rank": rr,
            "ndcg_at_k": n,
        })

    n_queries = len(per_query_results)
    return {
        "k": k,
        "n_queries": n_queries,
        "mean_recall_at_k": sum(recalls) / n_queries if n_queries else 0.0,
        "mrr": sum(rrs) / n_queries if n_queries else 0.0,
        "mean_ndcg_at_k": sum(ndcgs) / n_queries if n_queries else 0.0,
        "per_query": per_query_scores,
    }


if __name__ == "__main__":
    # Smoke test against toy data — sanity-check before wiring in real retrieval.
    toy_results = [
        {
            "retrieved": ["path-params.md", "query-params.md", "body.md"],
            "relevant": {"path-params.md"},
        },
        {
            "retrieved": ["query-params.md", "path-params.md", "body.md"],
            "relevant": {"path-params.md"},
        },
        {
            "retrieved": ["body.md", "query-params.md", "dependencies.md"],
            "relevant": {"path-params.md"},  # miss entirely
        },
    ]

    result = evaluate_retrieval(toy_results, k=3)
    print(f"Recall@3: {result['mean_recall_at_k']:.3f}")
    print(f"MRR:      {result['mrr']:.3f}")
    print(f"nDCG@3:   {result['mean_ndcg_at_k']:.3f}")

    # Expected: query 1 hits at rank 1 (recall=1, rr=1, ndcg=1)
    #           query 2 hits at rank 2 (recall=1, rr=0.5, ndcg~0.63)
    #           query 3 misses (recall=0, rr=0, ndcg=0)
    # Mean recall = 0.667, MRR = 0.5, mean nDCG ~ 0.544
