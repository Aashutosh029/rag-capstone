"""
Standalone timing test for the reranking layer (Phase 4, Step 3).

Runs a handful of real queries through actual hybrid retrieval (not
synthetic data) and times the reranker in isolation — separate from
generation — so we get an honest per-query rerank cost to decide
always-on vs. opt-in (see DECISIONS.md).

Usage:
    python test_rerank_timing.py
"""

import logging
import time

from src.rerank.config import RERANK_TOP_N
from src.rerank.reranker import get_reranker, rerank
from src.retrieve.hybrid_retriever import hybrid_retrieve  # adjust import path if different

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Include the known problem case (Query Params vs. Path Params confusion)
# plus a few other representative queries.
TEST_QUERIES = [
    "How do I declare a path parameter?",
    "How do I declare a query parameter?",
    "What is dependency injection in FastAPI?",
    "How do I handle request bodies with Pydantic models?",
    "How do I set up CORS middleware?",
]


def run_timing_test():
    print("=" * 70)
    print("Reranker standalone timing test")
    print("=" * 70)

    # Force model load up front so it's not counted in per-query timing.
    print("\nLoading reranker model (one-time cost)...")
    load_start = time.perf_counter()
    get_reranker()
    load_elapsed = time.perf_counter() - load_start
    print(f"Model load time: {load_elapsed:.2f}s\n")

    results = []

    for query in TEST_QUERIES:
        print("-" * 70)
        print(f"Query: {query}")

        # Real retrieval: get RERANK_TOP_N candidates via hybrid RRF fusion.
        retrieve_start = time.perf_counter()
        candidates = hybrid_retrieve(query, top_k=RERANK_TOP_N)
        retrieve_elapsed = time.perf_counter() - retrieve_start
        print(f"  Retrieval: {len(candidates)} candidates in {retrieve_elapsed:.3f}s")

        # Rerank timing, isolated.
        rerank_start = time.perf_counter()
        reranked = rerank(query, candidates, text_key="chunk_text")
        rerank_elapsed = time.perf_counter() - rerank_start
        print(f"  Rerank:    {len(reranked)} results in {rerank_elapsed:.3f}s")

        print(f"  Top result: [{reranked[0]['doc_title']}] score={reranked[0]['rerank_score']:.4f}")
        for r in reranked[:3]:
            print(f"    - {r['doc_title']} (heading: {r['heading']}) -> {r['rerank_score']:.4f}")

        results.append(
            {
                "query": query,
                "retrieve_s": retrieve_elapsed,
                "rerank_s": rerank_elapsed,
                "n_candidates": len(candidates),
            }
        )

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"{'Query':<50} {'Retrieve(s)':>12} {'Rerank(s)':>12}")
    for r in results:
        q_short = r["query"][:47] + "..." if len(r["query"]) > 50 else r["query"]
        print(f"{q_short:<50} {r['retrieve_s']:>12.3f} {r['rerank_s']:>12.3f}")

    avg_rerank = sum(r["rerank_s"] for r in results) / len(results)
    max_rerank = max(r["rerank_s"] for r in results)
    print(f"\nModel load time (one-time):  {load_elapsed:.2f}s")
    print(f"Avg rerank time per query:   {avg_rerank:.3f}s")
    print(f"Max rerank time per query:   {max_rerank:.3f}s")
    print(f"\nAdd to existing llama3.1:8b generation time (~100-110s) to")
    print(f"estimate full /query latency with reranking always-on.")


if __name__ == "__main__":
    run_timing_test()