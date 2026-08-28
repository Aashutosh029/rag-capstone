"""
src/eval/retrieval_eval.py

Runs the QA set through hybrid_retrieve() and rerank() to compute
Recall@K, MRR, and nDCG@K both pre-rerank and post-rerank, using the
file-level relevance proxy (retrieved chunk's filepath == QA pair's
source_file — see DECISIONS.md).

Run with RERANK_ENABLED=true (the default) so rerank() actually reranks
rather than passing candidates through unscored — this script calls
hybrid_retrieve() and rerank() explicitly itself, so both pre- and
post-rerank rankings are computed in a single pass; no subprocess
ablation needed here (that's reserved for the generation-eval ablation,
where RERANK_ENABLED gates the full answer_query() pipeline).
"""

import json
import os
from pathlib import Path

from src.retrieve.hybrid_retriever import hybrid_retrieve
from src.rerank.reranker import rerank
from src.rerank.config import RERANK_TOP_N
from src.eval.metrics import evaluate_retrieval
import warnings

warnings.filterwarnings("ignore", message=".*XLMRobertaTokenizerFast.*")

QA_PAIRS_PATH = os.getenv("QA_PAIRS_PATH", "eval/qa_pairs.jsonl")
RESULTS_DIR = os.getenv("EVAL_RESULTS_DIR", "eval/results")
EVAL_K = int(os.getenv("EVAL_K", "5"))


def dedupe_preserve_order(items: list[str]) -> list[str]:
    """Collapse to unique items, keeping each item's first (best-ranked) occurrence."""
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def normalize_filepath(fp: str) -> str:
    """Normalize Windows/Linux paths and strip base directory prefix."""
    fp = fp.replace("\\", "/")
    for prefix in ["data/raw/tutorial/", "data/raw/"]:
        if fp.startswith(prefix):
            return fp[len(prefix):]
    return fp


def load_qa_pairs(path: str) -> list[dict]:
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


def run_retrieval_eval(qa_pairs: list[dict], k: int) -> dict:
    pre_rerank_rows = []
    post_rerank_rows = []
    debug_rows = []

    for qa in qa_pairs:
        query = qa["question"]
        relevant = {qa["source_file"]}

        candidates = hybrid_retrieve(query, top_k=RERANK_TOP_N)
        pre_filepaths_raw = [normalize_filepath(c["filepath"]) for c in candidates]
        pre_filepaths = dedupe_preserve_order(pre_filepaths_raw)

        reranked = rerank(query, candidates, top_k=RERANK_TOP_N, text_key="chunk_text")
        post_filepaths_raw = [normalize_filepath(r["filepath"]) for r in reranked]
        post_filepaths = dedupe_preserve_order(post_filepaths_raw)

        pre_rerank_rows.append({"retrieved": pre_filepaths, "relevant": relevant})
        post_rerank_rows.append({"retrieved": post_filepaths, "relevant": relevant})

        debug_rows.append({
            "question": query,
            "source_file": qa["source_file"],
            "pre_rerank_top_5": pre_filepaths_raw[:5],
            "post_rerank_top_5": post_filepaths_raw[:5],
        })

    pre_metrics = evaluate_retrieval(pre_rerank_rows, k)
    post_metrics = evaluate_retrieval(post_rerank_rows, k)

    return {
        "k": k,
        "n_queries": len(qa_pairs),
        "pre_rerank": pre_metrics,
        "post_rerank": post_metrics,
        "debug": debug_rows,
    }


def main():
    qa_pairs = load_qa_pairs(QA_PAIRS_PATH)
    print(f"Loaded {len(qa_pairs)} QA pairs from {QA_PAIRS_PATH}")

    results = run_retrieval_eval(qa_pairs, EVAL_K)

    print(f"\n--- Retrieval metrics @ k={EVAL_K} ---")
    print(f"Pre-rerank  Recall@{EVAL_K}: {results['pre_rerank']['mean_recall_at_k']:.3f}  "
          f"MRR: {results['pre_rerank']['mrr']:.3f}  "
          f"nDCG@{EVAL_K}: {results['pre_rerank']['mean_ndcg_at_k']:.3f}")
    print(f"Post-rerank Recall@{EVAL_K}: {results['post_rerank']['mean_recall_at_k']:.3f}  "
          f"MRR: {results['post_rerank']['mrr']:.3f}  "
          f"nDCG@{EVAL_K}: {results['post_rerank']['mean_ndcg_at_k']:.3f}")

    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    out_path = Path(RESULTS_DIR) / "retrieval_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
