"""Verify SciFact retrieval metrics from qrels and saved per-query results."""

import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
QRELS_PATH = ROOT / "data" / "raw" / "scifact" / "qrels" / "test.tsv"
QUERIES_PATH = ROOT / "data" / "processed" / "scifact" / "test_queries.jsonl"
RESULTS_PATH = ROOT / "eval_results" / "per_query.json"
CONFIGS = ("dense", "sparse", "hybrid")


def load_qrels(path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    with path.open(encoding="utf-8") as file:
        next(file)
        for line in file:
            query_id, external_id, score = line.rstrip("\n").split("\t")
            if int(score) > 0:
                qrels.setdefault(query_id, set()).add(external_id)
    return qrels


def load_query_texts(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8") as file:
        return {
            record["_id"]: record["text"]
            for record in map(json.loads, file)
        }


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return sum(item in relevant for item in retrieved[:k]) / len(relevant) if relevant else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    actual = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(retrieved[:k], start=1)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return actual / ideal if ideal else 0.0


def calculate_metrics(rows: list[dict], qrels: dict[str, set[str]]) -> tuple[float, ...]:
    recalls_at_5 = []
    recalls_at_10 = []
    reciprocal_ranks = []
    ndcgs_at_10 = []

    for row in rows:
        relevant = qrels.get(str(row["query_id"]), set())
        retrieved = row["retrieved"]
        recalls_at_5.append(recall_at_k(retrieved, relevant, 5))
        recalls_at_10.append(recall_at_k(retrieved, relevant, 10))
        reciprocal_ranks.append(reciprocal_rank(retrieved, relevant))
        ndcgs_at_10.append(ndcg_at_k(retrieved, relevant, 10))

    count = len(rows)
    return tuple(
        sum(values) / count if count else 0.0
        for values in (recalls_at_5, recalls_at_10, reciprocal_ranks, ndcgs_at_10)
    )


def main() -> None:
    qrels = load_qrels(QRELS_PATH)
    query_texts = load_query_texts(QUERIES_PATH)
    per_query = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    print("Configuration       Recall@5  Recall@10       MRR  nDCG@10")
    print("-" * 60)
    for config in CONFIGS:
        recall_5, recall_10, mrr, ndcg_10 = calculate_metrics(per_query[config], qrels)
        print(f"{config:<18} {recall_5:>8.4f}  {recall_10:>9.4f}  {mrr:>8.4f}  {ndcg_10:>8.4f}")

    print("\nFirst 3 hybrid queries")
    for row in per_query["hybrid"][:3]:
        query_id = str(row["query_id"])
        print(f"\nQuery ID: {query_id}")
        print(f"Query: {query_texts[query_id]}")
        print(f"Retrieved external_ids: {row['retrieved']}")
        print(f"Relevant external_ids: {sorted(qrels.get(query_id, set()))}")


if __name__ == "__main__":
    main()