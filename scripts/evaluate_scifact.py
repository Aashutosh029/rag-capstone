"""
scripts/evaluate_scifact.py

SciFact retrieval evaluation script against the test split using qrels as
ground truth.

Evaluates retrieval in four configurations:
1. Dense-only retrieval (BGE-M3 dense + pgvector cosine <=> ANN)
2. Sparse-only retrieval (BGE-M3 lexical weights + Python dot product)
3. Hybrid retrieval (Dense + Sparse fused via RRF, k=60)
4. Hybrid + Cross-Encoder reranking (BGE-reranker-v2-m3)

Metrics reported per configuration:
- Recall@5, Recall@10
- MRR (Mean Reciprocal Rank)
- nDCG@5, nDCG@10

Reuses existing metric calculations from src.eval.metrics.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.retrieve.hybrid_retriever import (
    embed_query,
    dense_search,
    sparse_dot_product,
    rrf_fuse,
    get_connection,
    TOP_N_PER_MODE,
    RRF_K,
)
from src.rerank.reranker import rerank, get_reranker
from src.rerank.config import RERANK_TOP_N
from src.eval.metrics import evaluate_retrieval, recall_at_k, reciprocal_rank, ndcg_at_k

# Default paths
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "scifact"
RAW_DIR = REPO_ROOT / "data" / "raw" / "scifact"
TEST_QUERIES_PATH = PROCESSED_DIR / "test_queries.jsonl"
QRELS_PATH = RAW_DIR / "qrels" / "test.tsv"
DEFAULT_OUT_JSON = PROCESSED_DIR / "evaluation_results.json"
DEFAULT_OUT_MD = PROCESSED_DIR / "evaluation_results.md"


def dedupe_preserve_order(items: list[str]) -> list[str]:
    """Collapse to unique items, keeping each item's first (best-ranked) occurrence."""
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def load_test_queries(path: Path, limit: int | None = None) -> list[dict]:
    """Load test queries from JSONL: list of dicts with '_id' and 'text'."""
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            queries.append(record)
            if limit is not None and len(queries) >= limit:
                break
    return queries


def load_qrels(path: Path) -> dict[str, set[str]]:
    """
    Load ground truth qrels: query_id -> set of relevant corpus_ids (score > 0).
    """
    qrels: dict[str, set[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()  # query-id\tcorpus-id\tscore
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                qid, cid, score = parts[0], parts[1], int(parts[2])
                if score > 0:
                    qrels.setdefault(qid, set()).add(cid)
    return qrels


def preload_corpus_cache(conn) -> tuple[dict[int, str], dict[int, str], dict[int, dict[str, float]]]:
    """
    Preloads in-memory corpus caches to eliminate redundant DB fetches across 300 queries:
    1. chunk_id -> external_id (SciFact doc ID)
    2. chunk_id -> chunk_text (for reranker)
    3. chunk_id -> sparse_vector (for fast in-memory dot product)
    """
    print("[Corpus Cache] Preloading chunk metadata and sparse vectors into memory...", flush=True)
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        # Join chunks with documents to resolve external_id
        cur.execute(
            """
            SELECT c.id, d.external_id, c.chunk_text, c.sparse_vector
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            WHERE c.session_id IS NULL;
            """
        )
        rows = cur.fetchall()

    chunk_to_ext = {}
    chunk_texts = {}
    all_sparse_vectors = {}

    for cid, ext_id, text, sparse_vec in rows:
        chunk_to_ext[cid] = str(ext_id)
        chunk_texts[cid] = text
        all_sparse_vectors[cid] = sparse_vec or {}

    elapsed = time.perf_counter() - t0
    print(
        f"[Corpus Cache] Cached {len(chunk_to_ext):,} chunks "
        f"({len(set(chunk_to_ext.values())):,} unique docs) in {elapsed:.2f}s\n",
        flush=True,
    )
    return chunk_to_ext, chunk_texts, all_sparse_vectors


def score_sparse_in_memory(
    query_sparse: dict[str, float],
    all_sparse: dict[int, dict[str, float]],
    top_n: int = 25,
) -> list[tuple[int, float]]:
    """Score sparse dot products directly in memory."""
    scored = [
        (chunk_id, sparse_dot_product(query_sparse, chunk_sparse))
        for chunk_id, chunk_sparse in all_sparse.items()
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]


def compute_config_metrics(per_query_rows: list[dict]) -> dict[str, float]:
    """
    Compute Recall@5, Recall@10, MRR, nDCG@5, nDCG@10 using src.eval.metrics.
    """
    eval_k5 = evaluate_retrieval(per_query_rows, k=5)
    eval_k10 = evaluate_retrieval(per_query_rows, k=10)

    return {
        "recall_at_5": eval_k5["mean_recall_at_k"],
        "recall_at_10": eval_k10["mean_recall_at_k"],
        "mrr": eval_k5["mrr"],
        "ndcg_at_5": eval_k5["mean_ndcg_at_k"],
        "ndcg_at_10": eval_k10["mean_ndcg_at_k"],
    }


def format_table(results: dict[str, dict[str, float]], n_queries: int) -> str:
    """Format evaluation results into a clean CLI string table."""
    lines = [
        "=" * 82,
        f"SciFact Retrieval Evaluation Results ({n_queries} queries)",
        "=" * 82,
        f"{'Configuration':<30} {'Recall@5':>10} {'Recall@10':>10} {'MRR':>10} {'nDCG@5':>10} {'nDCG@10':>10}",
        "-" * 82,
    ]

    labels = [
        ("dense", "1. Dense-only"),
        ("sparse", "2. Sparse-only"),
        ("hybrid", "3. Hybrid (RRF)"),
        ("hybrid_rerank", "4. Hybrid + Reranker"),
    ]

    for key, name in labels:
        if key in results:
            m = results[key]
            lines.append(
                f"{name:<30} {m['recall_at_5']:>10.4f} {m['recall_at_10']:>10.4f} "
                f"{m['mrr']:>10.4f} {m['ndcg_at_5']:>10.4f} {m['ndcg_at_10']:>10.4f}"
            )

    lines.append("=" * 82)
    return "\n".join(lines)


def format_markdown(results: dict[str, dict[str, float]], n_queries: int) -> str:
    """Format evaluation results into Markdown document."""
    lines = [
        f"# SciFact Retrieval Evaluation Results",
        "",
        f"- **Dataset:** SciFact test split (`data/processed/scifact/test_queries.jsonl`)",
        f"- **Ground Truth:** BEIR SciFact qrels (`data/raw/scifact/qrels/test.tsv`)",
        f"- **Queries Evaluated:** {n_queries}",
        f"- **Evaluation Cutoffs:** Top-10 retrieved items, deduplicated by parent document external_id",
        "",
        "## Summary Metrics Comparison",
        "",
        "| Configuration | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10 |",
        "|:---|---:|---:|---:|---:|---:|",
    ]

    labels = [
        ("dense", "1. Dense-only"),
        ("sparse", "2. Sparse-only"),
        ("hybrid", "3. Hybrid (RRF)"),
        ("hybrid_rerank", "4. Hybrid + Reranker"),
    ]

    for key, name in labels:
        if key in results:
            m = results[key]
            lines.append(
                f"| **{name}** | {m['recall_at_5']:.4f} | {m['recall_at_10']:.4f} | "
                f"{m['mrr']:.4f} | {m['ndcg_at_5']:.4f} | {m['ndcg_at_10']:.4f} |"
            )

    lines.extend([
        "",
        "## Methodology Notes",
        "",
        "1. **Dense Retrieval:** BGE-M3 dense embeddings (1024-dim), indexed via pgvector HNSW (`<=>` cosine distance).",
        "2. **Sparse Retrieval:** BGE-M3 lexical weights, exact term matching via inner product.",
        "3. **Hybrid Retrieval:** Reciprocal Rank Fusion (RRF, $k=60$) combining top dense and sparse candidate pools.",
        "4. **Cross-Encoder Reranking:** Candidate chunks from RRF re-scored using `BAAI/bge-reranker-v2-m3`.",
        "5. **Document Deduplication:** Because multiple chunks can belong to the same parent document, retrieved chunks are mapped to their parent document's `external_id` and deduplicated preserving rank order (best-chunk pooling) before evaluating at K=5 and K=10.",
    ])
    return "\n".join(lines)


def run_evaluation(
    limit: int | None = None,
    skip_rerank: bool = False,
    candidate_pool_size: int = 25,
    rerank_pool_size: int = 15,
    log_interval: int = 50,
    out_json: Path = DEFAULT_OUT_JSON,
    out_md: Path = DEFAULT_OUT_MD,
    dump_per_query: bool = False,
    query_start: int = 0,
    query_limit: int | None = None,
):
    load_dotenv()
    all_queries = load_test_queries(TEST_QUERIES_PATH, limit=limit)
    queries = all_queries[query_start:query_start + query_limit if query_limit is not None else None]
    query_end = query_start + query_limit if query_limit is not None else query_start + len(queries)
    qrels = load_qrels(QRELS_PATH)
    n_queries = len(queries)

    print(f"Loaded {n_queries} test queries.")
    print(f"Loaded {len(qrels)} qrels query mappings.")
    print(f"Configurations to run: Dense, Sparse, Hybrid" + ("" if skip_rerank else ", Hybrid+Reranker"))
    print(f"Progress logging interval: every {log_interval} queries\n")

    conn = get_connection()
    try:
        chunk_to_ext, chunk_texts, all_sparse = preload_corpus_cache(conn)

        if not skip_rerank:
            print("[Reranker] Pre-warming BGE-reranker-v2-m3 model...", flush=True)
            get_reranker()
            print("[Reranker] Model ready.\n", flush=True)

        dense_rows = []
        sparse_rows = []
        hybrid_rows = []
        rerank_rows = []
        per_query_rows = {"dense": [], "sparse": [], "hybrid": []}
        per_query_rerank_rows = []

        t_start = time.perf_counter()

        for idx, q_record in enumerate(queries, start=1):
            qid = str(q_record["_id"])
            qtext = q_record["text"]
            relevant_docs = qrels.get(qid, set())

            # 1. Embed query (shared across dense and sparse)
            dense_vec, sparse_vec = embed_query(qtext)

            # 2. Dense search (pull candidates from DB via pgvector)
            dense_candidates = dense_search(conn, dense_vec, top_n=candidate_pool_size, session_id=None)
            # Map to external_id and deduplicate
            dense_docs = dedupe_preserve_order([chunk_to_ext[cid] for cid, _ in dense_candidates if cid in chunk_to_ext])[:10]
            dense_rows.append({"retrieved": dense_docs, "relevant": relevant_docs})

            # 3. Sparse search (scored in-memory across all cached chunks)
            sparse_candidates = score_sparse_in_memory(sparse_vec, all_sparse, top_n=candidate_pool_size)
            # Map to external_id and deduplicate
            sparse_docs = dedupe_preserve_order([chunk_to_ext[cid] for cid, _ in sparse_candidates if cid in chunk_to_ext])[:10]
            sparse_rows.append({"retrieved": sparse_docs, "relevant": relevant_docs})

            # 4. Hybrid search (RRF fusion of top candidates)
            fused_candidates = rrf_fuse(
                dense_candidates[:TOP_N_PER_MODE],
                sparse_candidates[:TOP_N_PER_MODE],
                rrf_k=RRF_K,
            )
            hybrid_docs = dedupe_preserve_order([chunk_to_ext[cid] for cid, _ in fused_candidates if cid in chunk_to_ext])[:10]
            hybrid_rows.append({"retrieved": hybrid_docs, "relevant": relevant_docs})
            if dump_per_query:
                per_query_rows["dense"].append({"query_id": qid, "retrieved": dense_docs})
                per_query_rows["sparse"].append({"query_id": qid, "retrieved": sparse_docs})
                per_query_rows["hybrid"].append({"query_id": qid, "retrieved": hybrid_docs})

            # 5. Hybrid + Cross-encoder rerank
            if not skip_rerank:
                top_fused_chunks = fused_candidates[:rerank_pool_size]
                candidates_for_rerank = [
                    {
                        "chunk_id": cid,
                        "rrf_score": score,
                        "chunk_text": chunk_texts.get(cid, ""),
                    }
                    for cid, score in top_fused_chunks
                    if cid in chunk_texts
                ]

                reranked = rerank(
                    qtext,
                    candidates_for_rerank,
                    top_k=rerank_pool_size,
                    text_key="chunk_text",
                )
                rerank_docs = dedupe_preserve_order(
                    [chunk_to_ext[r["chunk_id"]] for r in reranked if r["chunk_id"] in chunk_to_ext]
                )[:10]
                rerank_rows.append({"retrieved": rerank_docs, "relevant": relevant_docs})
                if dump_per_query:
                    per_query_rerank_rows.append({"query_id": qid, "retrieved": rerank_docs})

            # Progress logging
            if idx % log_interval == 0 or idx == n_queries:
                elapsed = time.perf_counter() - t_start
                avg_time = elapsed / idx
                remaining = (n_queries - idx) * avg_time
                print(
                    f"[{idx:3d}/{n_queries}] Progress: {idx/n_queries*100:5.1f}% | "
                    f"Elapsed: {elapsed:6.1f}s | Avg/query: {avg_time:5.2f}s | "
                    f"Est. remaining: {remaining:6.1f}s",
                    flush=True,
                )

        total_elapsed = time.perf_counter() - t_start
        print(f"\nCompleted evaluation of {n_queries} queries in {total_elapsed:.1f}s ({total_elapsed/60:.2f} min).\n")

        # Compute metrics across all rows
        results = {
            "dense": compute_config_metrics(dense_rows),
            "sparse": compute_config_metrics(sparse_rows),
            "hybrid": compute_config_metrics(hybrid_rows),
        }
        if not skip_rerank:
            results["hybrid_rerank"] = compute_config_metrics(rerank_rows)

        # Print comparison table
        table_str = format_table(results, n_queries)
        print(table_str)

        # Save JSON output
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_queries": n_queries,
            "total_elapsed_seconds": total_elapsed,
            "metrics": results,
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[Saved JSON] {out_json}")

        if dump_per_query:
            per_query_name = (
                f"per_query_{query_start}_{query_end}.json"
                if query_limit is not None
                else "per_query.json"
            )
            per_query_path = REPO_ROOT / "eval_results" / per_query_name
            per_query_path.parent.mkdir(parents=True, exist_ok=True)
            with open(per_query_path, "w", encoding="utf-8") as f:
                json.dump(per_query_rows, f, indent=2)
            print(f"[Saved Per-Query JSON] {per_query_path}")

        if dump_per_query and not skip_rerank:
            per_query_rerank_path = REPO_ROOT / "eval_results" / f"per_query_rerank_{query_start}_{query_end}.json"
            per_query_rerank_path.parent.mkdir(parents=True, exist_ok=True)
            with open(per_query_rerank_path, "w", encoding="utf-8") as f:
                json.dump({"rerank": per_query_rerank_rows}, f, indent=2)
            print(f"[Saved Rerank Per-Query JSON] {per_query_rerank_path}")

        # Save Markdown output
        out_md.parent.mkdir(parents=True, exist_ok=True)
        md_str = format_markdown(results, n_queries)
        with open(out_md, "w", encoding="utf-8") as f:
            f.write(md_str)
        print(f"[Saved Markdown] {out_md}\n")

    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate SciFact retrieval against test split qrels.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of queries to evaluate (e.g. 5 for smoke test). Default: evaluate all.",
    )
    parser.add_argument(
        "--query-start",
        type=int,
        default=0,
        help="Start index in the ordered test-query list (default: 0).",
    )
    parser.add_argument(
        "--query-limit",
        type=int,
        default=None,
        help="Number of queries to evaluate from query-start (default: all remaining).",
    )
    parser.add_argument(
        "--skip-rerank",
        action="store_true",
        help="Skip configuration 4 (Cross-Encoder reranking) for fast retrieval-only evaluation.",
    )
    parser.add_argument(
        "--candidate-pool-size",
        type=int,
        default=25,
        help="Number of chunks retrieved per mode before deduplication (default: 25).",
    )
    parser.add_argument(
        "--rerank-pool-size",
        type=int,
        default=RERANK_TOP_N,
        help=f"Number of hybrid RRF candidates passed to reranker (default: {RERANK_TOP_N}).",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=50,
        help="Print progress every N queries (default: 50).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help="Path to save evaluation_results.json",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=DEFAULT_OUT_MD,
        help="Path to save evaluation_results.md",
    )
    parser.add_argument(
        "--dump-per-query",
        action="store_true",
        help="Save per-query top-10 document IDs to eval_results/per_query.json.",
    )

    args = parser.parse_args()

    # If limit is smaller than log_interval, adjust log_interval to 1 so smoke test shows progress
    log_interval = args.log_interval
    if args.limit is not None and args.limit < log_interval:
        log_interval = 1

    output_json = args.output_json
    output_md = args.output_md
    if args.query_limit is not None:
        output_json = REPO_ROOT / "eval_results" / f"evaluation_results_{args.query_start}_{args.query_start + args.query_limit}.json"
        output_md = REPO_ROOT / "eval_results" / f"evaluation_results_{args.query_start}_{args.query_start + args.query_limit}.md"

    run_evaluation(
        limit=args.limit,
        skip_rerank=args.skip_rerank,
        candidate_pool_size=args.candidate_pool_size,
        rerank_pool_size=args.rerank_pool_size,
        log_interval=log_interval,
        out_json=output_json,
        out_md=output_md,
        dump_per_query=args.dump_per_query,
        query_start=args.query_start,
        query_limit=args.query_limit,
    )


if __name__ == "__main__":
    main()
