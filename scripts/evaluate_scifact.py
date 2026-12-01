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
from datetime import datetime
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.metrics import evaluate_retrieval, ndcg_at_k, recall_at_k, reciprocal_rank
from src.rerank.config import (
    RERANK_MODEL_NAME,
    RERANK_TOP_K,
    RERANK_TOP_N,
)
from src.rerank.reranker import get_reranker, rerank
from src.retrieve.hybrid_retriever import (
    RRF_K,
    TOP_N_PER_MODE,
    dense_search,
    embed_query,
    get_connection,
    rrf_fuse,
    sparse_dot_product,
)

# Default paths
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "scifact"
RAW_DIR = REPO_ROOT / "data" / "raw" / "scifact"
TEST_QUERIES_PATH = PROCESSED_DIR / "test_queries.jsonl"
QRELS_PATH = RAW_DIR / "qrels" / "test.tsv"
EVAL_RESULTS_DIR = REPO_ROOT / "eval_results"


def get_git_commit_hash() -> str:
    """Return short or full current git commit hash."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=str(REPO_ROOT)
        ).strip()
    except Exception:
        return "unknown"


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


def preload_corpus_cache(
    conn,
) -> tuple[dict[int, str], dict[int, str], dict[int, dict[str, float]]]:
    """
    Preloads in-memory corpus caches to eliminate redundant DB fetches across 300 queries:
    1. chunk_id -> external_id (SciFact doc ID)
    2. chunk_id -> chunk_text (for reranker)
    3. chunk_id -> sparse_vector (for fast in-memory dot product)
    """
    print(
        "[Corpus Cache] Preloading chunk metadata and sparse vectors into"
        " memory...",
        flush=True,
    )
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


def per_query_metrics(
    retrieved: list[str], relevant: set[str]
) -> dict[str, float]:
    """Compute exact per-query evaluation metrics matching src.eval.metrics."""
    return {
        "recall_at_5": float(recall_at_k(retrieved, relevant, k=5)),
        "recall_at_10": float(recall_at_k(retrieved, relevant, k=10)),
        "mrr": float(reciprocal_rank(retrieved, relevant)),
        "ndcg_at_5": float(ndcg_at_k(retrieved, relevant, k=5)),
        "ndcg_at_10": float(ndcg_at_k(retrieved, relevant, k=10)),
    }


def get_or_create_order(all_queries: list[dict], seed: int) -> list[dict]:
    """
    Shuffle all 300 queries ONCE with random.Random(seed) and save the full order
    to eval_results/scifact_order_seed<seed>.json (create only if missing, never overwrite).
    """
    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    order_file = EVAL_RESULTS_DIR / f"scifact_order_seed{seed}.json"
    if order_file.exists():
        with open(order_file, "r", encoding="utf-8") as f:
            order = json.load(f)
        print(
            f"[Order] Loaded existing shuffled order from {order_file.name}"
            f" (n={len(order)})",
            flush=True,
        )
        return order

    # Shuffle all queries once with fixed seed
    shuffled = list(all_queries)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    with open(order_file, "w", encoding="utf-8") as f:
        json.dump(shuffled, f, indent=2)
    print(
        f"[Order] Created and saved shuffled order to {order_file.name}"
        f" (n={len(shuffled)}, seed={seed})",
        flush=True,
    )
    return shuffled


def load_done_query_ids(jsonl_path: Path, target_config: str) -> set[str]:
    """Load set of query IDs already recorded in JSONL for target config."""
    if not jsonl_path.exists():
        return set()
    done = set()
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("config") == target_config:
                    done.add(str(rec.get("query_id")))
            except json.JSONDecodeError:
                continue
    return done


def write_metadata_sidecar(
    output_jsonl: Path,
    seed: int,
    candidate_pool_size: int,
    rerank_pool_size: int,
) -> None:
    """Write metadata sidecar JSON and initial JSONL header record."""
    meta_path = output_jsonl.with_suffix(".meta.json")
    meta = {
        "git_commit": get_git_commit_hash(),
        "date": datetime.now().isoformat(),
        "seed": seed,
        "candidate_pool_size": candidate_pool_size,
        "TOP_N_PER_MODE": TOP_N_PER_MODE,
        "RRF_K": RRF_K,
        "RERANK_TOP_N": rerank_pool_size,
        "RERANK_TOP_K": RERANK_TOP_K,
        "reranker_model_name": RERANK_MODEL_NAME,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(
        f"[Metadata] Wrote evaluation metadata to {meta_path.name}", flush=True
    )

    # If JSONL is new or empty, write header record
    if not output_jsonl.exists() or output_jsonl.stat().st_size == 0:
        header_rec = {"record_type": "header", **meta}
        with open(output_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(header_rec) + "\n")


def compute_config_metrics(
    per_query_rows: list[dict],
) -> dict[str, float] | None:
    """
    Compute Recall@5, Recall@10, MRR, nDCG@5, nDCG@10 using src.eval.metrics.
    Returns None if per_query_rows is empty.
    """
    if not per_query_rows:
        return None
    eval_k5 = evaluate_retrieval(per_query_rows, k=5)
    eval_k10 = evaluate_retrieval(per_query_rows, k=10)

    return {
        "recall_at_5": eval_k5["mean_recall_at_k"],
        "recall_at_10": eval_k10["mean_recall_at_k"],
        "mrr": eval_k5["mrr"],
        "ndcg_at_5": eval_k5["mean_ndcg_at_k"],
        "ndcg_at_10": eval_k10["mean_ndcg_at_k"],
    }


def format_table(
    results: dict[str, dict[str, float] | None], n_queries: int
) -> str:
    """Format evaluation results into a clean CLI string table."""
    active_results = {k: v for k, v in results.items() if v is not None}
    if not active_results:
        return (
            "\n[Summary] No new in-memory metrics computed in this batch"
            " (--rerank-only / --resume active).\nSee aggregate_scifact.py for"
            " full aggregated results across all recorded queries.\n"
        )

    lines = [
        "=" * 82,
        f"SciFact Retrieval Evaluation Results ({n_queries} queries in batch)",
        "=" * 82,
        (
            f"{'Configuration':<30} {'Recall@5':>10} {'Recall@10':>10}"
            f" {'MRR':>10} {'nDCG@5':>10} {'nDCG@10':>10}"
        ),
        "-" * 82,
    ]

    labels = [
        ("dense", "1. Dense-only"),
        ("sparse", "2. Sparse-only"),
        ("hybrid", "3. Hybrid (RRF)"),
        ("hybrid_rerank", "4. Hybrid + Reranker"),
    ]

    for key, name in labels:
        if key in active_results:
            m = active_results[key]
            lines.append(
                f"{name:<30} {m['recall_at_5']:>10.4f}"
                f" {m['recall_at_10']:>10.4f} {m['mrr']:>10.4f}"
                f" {m['ndcg_at_5']:>10.4f} {m['ndcg_at_10']:>10.4f}"
            )

    lines.append("=" * 82)
    return "\n".join(lines)


def format_markdown(
    results: dict[str, dict[str, float] | None], n_queries: int
) -> str:
    """Format evaluation results into Markdown document."""
    active_results = {k: v for k, v in results.items() if v is not None}
    if not active_results:
        return (
            "# SciFact Retrieval Evaluation Results\n\nNo new in-memory"
            " metrics computed in this batch (--rerank-only / --resume"
            " active).\nSee aggregate_scifact.py for full aggregated results.\n"
        )

    lines = [
        "# SciFact Retrieval Evaluation Results",
        "",
        (
            "- **Dataset:** SciFact test split"
            " (`data/processed/scifact/test_queries.jsonl`)"
        ),
        (
            "- **Ground Truth:** BEIR SciFact qrels"
            " (`data/raw/scifact/qrels/test.tsv`)"
        ),
        f"- **Queries Evaluated in Batch:** {n_queries}",
        (
            "- **Evaluation Cutoffs:** Top-10 retrieved items, deduplicated by"
            " parent document external_id"
        ),
        "",
        "## Summary Metrics Comparison",
        "",
        (
            "| Configuration | Recall@5 | Recall@10 | MRR | nDCG@5 | nDCG@10"
            " |"
        ),
        "|:---|---:|---:|---:|---:|---:|",
    ]

    labels = [
        ("dense", "1. Dense-only"),
        ("sparse", "2. Sparse-only"),
        ("hybrid", "3. Hybrid (RRF)"),
        ("hybrid_rerank", "4. Hybrid + Reranker"),
    ]

    for key, name in labels:
        if key in active_results:
            m = active_results[key]
            lines.append(
                f"| **{name}** | {m['recall_at_5']:.4f} |"
                f" {m['recall_at_10']:.4f} | {m['mrr']:.4f} |"
                f" {m['ndcg_at_5']:.4f} | {m['ndcg_at_10']:.4f} |"
            )

    lines.extend([
        "",
        "## Methodology Notes",
        "",
        (
            "1. **Dense Retrieval:** BGE-M3 dense embeddings (1024-dim),"
            " indexed via pgvector HNSW (`<=>` cosine distance)."
        ),
        (
            "2. **Sparse Retrieval:** BGE-M3 lexical weights, exact term"
            " matching via inner product."
        ),
        (
            "3. **Hybrid Retrieval:** Reciprocal Rank Fusion (RRF, $k=60$)"
            " combining top dense and sparse candidate pools."
        ),
        (
            "4. **Cross-Encoder Reranking:** Candidate chunks from RRF"
            " re-scored using `BAAI/bge-reranker-v2-m3`."
        ),
        (
            "5. **Document Deduplication:** Because multiple chunks can belong"
            " to the same parent document, retrieved chunks are mapped to"
            " their parent document's `external_id` and deduplicated preserving"
            " rank order (best-chunk pooling) before evaluating at K=5 and"
            " K=10."
        ),
    ])
    return "\n".join(lines)


def run_evaluation(
    limit: int | None = None,
    skip_rerank: bool = False,
    candidate_pool_size: int = 25,
    rerank_pool_size: int = RERANK_TOP_N,
    log_interval: int = 50,
    out_json: Path | None = None,
    out_md: Path | None = None,
    dump_per_query: bool = False,
    query_start: int = 0,
    query_limit: int | None = None,
    seed: int = 42,
    sample_size: int | None = None,
    batch_start: int = 0,
    batch_size: int | None = None,
    resume: bool = False,
    rerank_only: bool = False,
    output_jsonl: Path | None = None,
):
    load_dotenv()
    all_queries = load_test_queries(TEST_QUERIES_PATH, limit=limit)

    # Query pool selection: using full shuffled order if seed/batch flags provided
    if (
        sample_size is not None
        or batch_size is not None
        or seed != 42
        or rerank_only
        or resume
    ):
        full_order = get_or_create_order(all_queries, seed)
        pool = full_order[:sample_size] if sample_size is not None else full_order
        b_end = batch_start + batch_size if batch_size is not None else len(pool)
        queries = pool[batch_start:b_end]
        query_range_desc = f"order[{batch_start}:{b_end}] (pool={len(pool)})"
    else:
        q_end = (
            query_start + query_limit
            if query_limit is not None
            else len(all_queries)
        )
        queries = all_queries[query_start:q_end]
        query_range_desc = f"slice[{query_start}:{q_end}]"

    qrels = load_qrels(QRELS_PATH)
    n_queries = len(queries)

    # Establish JSONL output path
    if output_jsonl is None:
        output_jsonl = EVAL_RESULTS_DIR / f"scifact_eval_seed{seed}.jsonl"
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Write metadata sidecar and header record
    write_metadata_sidecar(
        output_jsonl, seed, candidate_pool_size, rerank_pool_size
    )

    # Establish output JSON/MD default paths (never overwrite baseline results)
    run_tag = (
        f"seed{seed}_b{batch_start}_{batch_start + n_queries}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    if out_json is None:
        out_json = EVAL_RESULTS_DIR / f"run_{run_tag}.json"
    if out_md is None:
        out_md = EVAL_RESULTS_DIR / f"run_{run_tag}.md"

    # Pre-load completed IDs if resume is active
    done_hybrid = (
        load_done_query_ids(output_jsonl, "hybrid") if resume else set()
    )
    done_rerank = (
        load_done_query_ids(output_jsonl, "hybrid_rerank") if resume else set()
    )

    if resume:
        print(
            f"[Resume] Found {len(done_hybrid)} hybrid records and"
            f" {len(done_rerank)} rerank records in {output_jsonl.name}",
            flush=True,
        )

    print(f"Loaded {n_queries} queries for this batch ({query_range_desc}).")
    print(f"Loaded {len(qrels)} qrels query mappings.")
    configs_to_run = (
        "Hybrid+Reranker only"
        if rerank_only
        else (
            "Dense, Sparse, Hybrid"
            + ("" if skip_rerank else ", Hybrid+Reranker")
        )
    )
    print(f"Configurations to run: {configs_to_run}")
    print(f"Streaming JSONL output: {output_jsonl}")
    print(f"Progress logging interval: every {log_interval} queries\n")

    conn = get_connection()
    try:
        chunk_to_ext, chunk_texts, all_sparse = preload_corpus_cache(conn)

        if not skip_rerank or rerank_only:
            print(
                "[Reranker] Pre-warming BGE-reranker-v2-m3 model...", flush=True
            )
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

            skip_base = resume and (qid in done_hybrid)
            skip_rr = (
                skip_rerank
                or (rerank_only and resume and (qid in done_rerank))
                or (not rerank_only and resume and (qid in done_rerank))
            )

            # If all required work for this query is already in JSONL, skip
            if rerank_only and (qid in done_rerank):
                continue
            if not rerank_only and skip_base and (skip_rerank or skip_rr):
                continue

            # 1. Embed query (shared across dense and sparse)
            dense_vec, sparse_vec = embed_query(qtext)

            # 2. Dense search (pull candidates from DB via pgvector)
            dense_candidates = dense_search(
                conn, dense_vec, top_n=candidate_pool_size, session_id=None
            )
            dense_docs = dedupe_preserve_order([
                chunk_to_ext[cid]
                for cid, _ in dense_candidates
                if cid in chunk_to_ext
            ])[:10]

            # 3. Sparse search (scored in-memory across all cached chunks)
            sparse_candidates = score_sparse_in_memory(
                sparse_vec, all_sparse, top_n=candidate_pool_size
            )
            sparse_docs = dedupe_preserve_order([
                chunk_to_ext[cid]
                for cid, _ in sparse_candidates
                if cid in chunk_to_ext
            ])[:10]

            # 4. Hybrid search (RRF fusion of top candidates)
            fused_candidates = rrf_fuse(
                dense_candidates[:TOP_N_PER_MODE],
                sparse_candidates[:TOP_N_PER_MODE],
                rrf_k=RRF_K,
            )
            hybrid_docs = dedupe_preserve_order([
                chunk_to_ext[cid]
                for cid, _ in fused_candidates
                if cid in chunk_to_ext
            ])[:10]

            # Stream base records to JSONL immediately
            if not rerank_only and not skip_base:
                with open(output_jsonl, "a", encoding="utf-8") as f_out:
                    for cfg_name, docs, cands in [
                        ("dense", dense_docs, dense_candidates),
                        ("sparse", sparse_docs, sparse_candidates),
                        ("hybrid", hybrid_docs, fused_candidates),
                    ]:
                        rec = {
                            "query_id": qid,
                            "config": cfg_name,
                            "retrieved_ids": docs,
                            "scores": [
                                float(c[1]) for c in cands[: len(docs)]
                            ],
                            "metrics": per_query_metrics(docs, relevant_docs),
                        }
                        f_out.write(json.dumps(rec) + "\n")
                        f_out.flush()

                dense_rows.append(
                    {"retrieved": dense_docs, "relevant": relevant_docs}
                )
                sparse_rows.append(
                    {"retrieved": sparse_docs, "relevant": relevant_docs}
                )
                hybrid_rows.append(
                    {"retrieved": hybrid_docs, "relevant": relevant_docs}
                )
                if dump_per_query:
                    per_query_rows["dense"].append(
                        {"query_id": qid, "retrieved": dense_docs}
                    )
                    per_query_rows["sparse"].append(
                        {"query_id": qid, "retrieved": sparse_docs}
                    )
                    per_query_rows["hybrid"].append(
                        {"query_id": qid, "retrieved": hybrid_docs}
                    )

            # 5. Hybrid + Cross-encoder rerank
            if (not skip_rerank or rerank_only) and (qid not in done_rerank):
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
                rerank_docs = dedupe_preserve_order([
                    chunk_to_ext[r["chunk_id"]]
                    for r in reranked
                    if r["chunk_id"] in chunk_to_ext
                ])[:10]

                rec_rr = {
                    "query_id": qid,
                    "config": "hybrid_rerank",
                    "retrieved_ids": rerank_docs,
                    "scores": [
                        float(r.get("score", 0.0))
                        for r in reranked[: len(rerank_docs)]
                    ],
                    "metrics": per_query_metrics(rerank_docs, relevant_docs),
                }
                with open(output_jsonl, "a", encoding="utf-8") as f_out:
                    f_out.write(json.dumps(rec_rr) + "\n")
                    f_out.flush()

                rerank_rows.append(
                    {"retrieved": rerank_docs, "relevant": relevant_docs}
                )
                if dump_per_query:
                    per_query_rerank_rows.append(
                        {"query_id": qid, "retrieved": rerank_docs}
                    )

            # Progress logging
            if idx % log_interval == 0 or idx == n_queries:
                elapsed = time.perf_counter() - t_start
                avg_time = elapsed / idx
                remaining = (n_queries - idx) * avg_time
                print(
                    f"[{idx:3d}/{n_queries}] Progress:"
                    f" {idx/n_queries*100:5.1f}% | Elapsed: {elapsed:6.1f}s |"
                    f" Avg/query: {avg_time:5.2f}s | Est. remaining:"
                    f" {remaining:6.1f}s",
                    flush=True,
                )

        total_elapsed = time.perf_counter() - t_start
        print(
            f"\nCompleted evaluation batch of {n_queries} queries in"
            f" {total_elapsed:.1f}s ({total_elapsed/60:.2f} min).\n"
        )

        # Compute in-memory metrics for queries executed in this batch
        results = {
            "dense": compute_config_metrics(dense_rows),
            "sparse": compute_config_metrics(sparse_rows),
            "hybrid": compute_config_metrics(hybrid_rows),
        }
        if not skip_rerank or rerank_only:
            results["hybrid_rerank"] = compute_config_metrics(rerank_rows)

        # Print comparison table
        table_str = format_table(results, n_queries)
        print(table_str)

        # Save JSON output (only non-None results)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_queries_in_batch": n_queries,
            "total_elapsed_seconds": total_elapsed,
            "metrics": {k: v for k, v in results.items() if v is not None},
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[Saved Batch JSON] {out_json}")

        if dump_per_query:
            per_query_path = EVAL_RESULTS_DIR / f"dump_per_query_{run_tag}.json"
            with open(per_query_path, "w", encoding="utf-8") as f:
                json.dump(per_query_rows, f, indent=2)
            print(f"[Saved Per-Query JSON] {per_query_path}")

        if dump_per_query and (not skip_rerank or rerank_only):
            per_query_rerank_path = (
                EVAL_RESULTS_DIR / f"dump_per_query_rerank_{run_tag}.json"
            )
            with open(per_query_rerank_path, "w", encoding="utf-8") as f:
                json.dump({"rerank": per_query_rerank_rows}, f, indent=2)
            print(f"[Saved Rerank Per-Query JSON] {per_query_rerank_path}")

        # Save Markdown output
        out_md.parent.mkdir(parents=True, exist_ok=True)
        md_str = format_markdown(results, n_queries)
        with open(out_md, "w", encoding="utf-8") as f:
            f.write(md_str)
        print(f"[Saved Batch Markdown] {out_md}\n")

    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate SciFact retrieval against test split qrels."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Limit number of queries to evaluate (e.g. 5 for smoke test)."
            " Default: evaluate all."
        ),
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
        help=(
            "Number of queries to evaluate from query-start (default: all"
            " remaining)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for query shuffling and sampling (default: 42).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Sample size drawn from full shuffled order (default: 300).",
    )
    parser.add_argument(
        "--batch-start",
        type=int,
        default=0,
        help="Batch starting index within sample/order (default: 0).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Number of queries to evaluate in this batch run.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip queries already recorded in output JSONL.",
    )
    parser.add_argument(
        "--rerank-only",
        action="store_true",
        help="Only execute and log Hybrid+Reranker configuration.",
    )
    parser.add_argument(
        "--skip-rerank",
        action="store_true",
        help=(
            "Skip configuration 4 (Cross-Encoder reranking) for fast"
            " retrieval-only evaluation."
        ),
    )
    parser.add_argument(
        "--candidate-pool-size",
        type=int,
        default=25,
        help=(
            "Number of chunks retrieved per mode before deduplication (default:"
            " 25)."
        ),
    )
    parser.add_argument(
        "--rerank-pool-size",
        type=int,
        default=RERANK_TOP_N,
        help=(
            "Number of hybrid RRF candidates passed to reranker (default:"
            f" {RERANK_TOP_N})."
        ),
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
        default=None,
        help="Path to save batch summary JSON (defaults to eval_results/run_*.json).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Path to save batch summary Markdown (defaults to eval_results/run_*.md).",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=None,
        help="Path to save streaming JSONL results.",
    )
    parser.add_argument(
        "--dump-per-query",
        action="store_true",
        help="Save per-query top-10 document IDs to eval_results/dump_per_query_*.json.",
    )

    args = parser.parse_args()

    # If limit or batch is small, adjust log_interval so progress is logged
    log_interval = args.log_interval
    batch_effective = (
        args.batch_size
        if args.batch_size is not None
        else (args.sample_size or args.limit)
    )
    if batch_effective is not None and batch_effective < log_interval:
        log_interval = max(1, batch_effective // 2)

    run_evaluation(
        limit=args.limit,
        skip_rerank=args.skip_rerank,
        candidate_pool_size=args.candidate_pool_size,
        rerank_pool_size=args.rerank_pool_size,
        log_interval=log_interval,
        out_json=args.output_json,
        out_md=args.output_md,
        dump_per_query=args.dump_per_query,
        query_start=args.query_start,
        query_limit=args.query_limit,
        seed=args.seed,
        sample_size=args.sample_size,
        batch_start=args.batch_start,
        batch_size=args.batch_size,
        resume=args.resume,
        rerank_only=args.rerank_only,
        output_jsonl=args.output_jsonl,
    )


if __name__ == "__main__":
    main()
