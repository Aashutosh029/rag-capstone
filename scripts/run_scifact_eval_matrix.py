"""
scripts/run_scifact_eval_matrix.py

Automated script to run the SciFact evaluation matrix on the CURRENT corpus.
Strictly follows the evaluation task protocol:
- STEP 0: Database and corpus integrity checks
- STEP 1: Checkpointed execution across all 300 test queries:
    Phase 1: Configs 1-3 (Dense only, Sparse only, Hybrid RRF no rerank)
    Phase 2: Config 4 (Hybrid RRF + rerank with RERANK_TOP_N=15)
    Phase 3: Config 5 (Hybrid RRF + rerank with RERANK_TOP_N=8)
- STEP 2: Computes Recall@5, Recall@10, MRR, nDCG@5, nDCG@10, mean + p95 latency (ms)
- STEP 3: Saves results to results/scifact_eval_<timestamp>.json and .csv
- STEP 4: Formats summary output for reporting
"""

import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import psycopg2
import torch
from dotenv import load_dotenv

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Import retrieval and reranking logic from existing modules WITHOUT modifying evaluate_scifact.py
from scripts.evaluate_scifact import (
    load_test_queries,
    load_qrels,
    preload_corpus_cache,
    score_sparse_in_memory,
    compute_config_metrics,
    dedupe_preserve_order,
    TEST_QUERIES_PATH,
    QRELS_PATH,
)
from src.retrieve.hybrid_retriever import (
    embed_query,
    dense_search,
    rrf_fuse,
    get_connection,
    TOP_N_PER_MODE,
    RRF_K,
)
from src.rerank.reranker import rerank, get_reranker
from src.eval.metrics import evaluate_retrieval

# Paths
RESULTS_DIR = REPO_ROOT / "results"
CHECKPOINT_PATH = RESULTS_DIR / "scifact_eval_checkpoint.json"


def step_0_integrity_checks(conn, qrels_path: Path) -> dict[str, Any]:
    print("=" * 70, flush=True)
    print("STEP 0: INTEGRITY CHECKS", flush=True)
    print("=" * 70, flush=True)

    with conn.cursor() as cur:
        # Document count
        cur.execute("SELECT COUNT(*) FROM documents;")
        doc_count = cur.fetchone()[0]

        # Chunk count
        cur.execute("SELECT COUNT(*) FROM chunks;")
        chunk_count = cur.fetchone()[0]

        # Unembedded chunks
        cur.execute("SELECT COUNT(*) FROM chunks WHERE dense_vector IS NULL OR sparse_vector IS NULL;")
        missing_embeds = cur.fetchone()[0]

        # Duplicate external_ids
        cur.execute("""
            SELECT external_id, COUNT(*) 
            FROM documents 
            WHERE external_id IS NOT NULL 
            GROUP BY external_id 
            HAVING COUNT(*) > 1;
        """)
        dup_rows = cur.fetchall()

        # Load external IDs in DB
        cur.execute("SELECT external_id FROM documents WHERE external_id IS NOT NULL;")
        db_external_ids = {str(r[0]) for r in cur.fetchall()}

    # Check qrels ground truth doc IDs
    ground_truth_cids = set()
    with open(qrels_path, "r", encoding="utf-8") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3 and int(parts[2]) > 0:
                ground_truth_cids.add(parts[1])

    missing_qrels_docs = ground_truth_cids - db_external_ids
    present_qrels_count = len(ground_truth_cids & db_external_ids)

    print(f"COUNT(documents)                                : {doc_count}", flush=True)
    print(f"COUNT(chunks)                                   : {chunk_count}", flush=True)
    print(f"COUNT(chunks missing dense OR sparse embedding) : {missing_embeds}", flush=True)
    print(f"Duplicate external_id rows (expect 0)          : {len(dup_rows)}", flush=True)
    for r in dup_rows:
        print(f"  duplicate: {r}", flush=True)
    print(f"Ground-truth relevant docs in test.tsv          : {len(ground_truth_cids)}", flush=True)
    print(f"Ground-truth docs present in documents table    : {present_qrels_count}/{len(ground_truth_cids)}", flush=True)
    print(f"Missing ground-truth doc IDs (expect 0)         : {len(missing_qrels_docs)}", flush=True)
    if missing_qrels_docs:
        print(f"  Missing IDs: {sorted(list(missing_qrels_docs))}", flush=True)
    print("=" * 70 + "\n", flush=True)

    return {
        "doc_count": doc_count,
        "chunk_count": chunk_count,
        "missing_embeds": missing_embeds,
        "duplicate_count": len(dup_rows),
        "total_gt_docs": len(ground_truth_cids),
        "present_gt_docs": present_qrels_count,
        "missing_gt_docs": list(sorted(missing_qrels_docs)),
    }


def load_checkpoint() -> dict[str, Any]:
    if CHECKPOINT_PATH.exists():
        try:
            with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                print(f"[Checkpoint] Resuming from existing checkpoint at {CHECKPOINT_PATH}", flush=True)
                print(f"  Phase A (configs 1-3) completed queries: {len(data.get('phase_a', {}))}", flush=True)
                print(f"  Phase B (config 4: top_15) completed queries: {len(data.get('phase_b', {}))}", flush=True)
                print(f"  Phase C (config 5: top_8) completed queries: {len(data.get('phase_c', {}))}\n", flush=True)
                return data
        except Exception as e:
            print(f"[Checkpoint WARNING] Failed to read checkpoint ({e}), starting fresh.", flush=True)
    return {"phase_a": {}, "phase_b": {}, "phase_c": {}}


def save_checkpoint(data: dict[str, Any]) -> None:
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = CHECKPOINT_PATH.with_suffix(".tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    temp_path.replace(CHECKPOINT_PATH)


def run_evaluation_matrix():
    load_dotenv()
    torch.set_num_threads(8)

    errors_and_retries: list[dict[str, Any]] = []

    conn = get_connection()
    try:
        # STEP 0: Integrity Checks
        step0_info = step_0_integrity_checks(conn, QRELS_PATH)

        # Preload corpus caches
        chunk_to_ext, chunk_texts, all_sparse = preload_corpus_cache(conn)

        # Load queries & qrels
        queries = load_test_queries(TEST_QUERIES_PATH)
        qrels = load_qrels(QRELS_PATH)
        n_queries = len(queries)
        print(f"Loaded {n_queries} test queries and {len(qrels)} qrels mappings.\n", flush=True)

        checkpoint_data = load_checkpoint()
        phase_a_data = checkpoint_data.get("phase_a", {})
        phase_b_data = checkpoint_data.get("phase_b", {})
        phase_c_data = checkpoint_data.get("phase_c", {})

        # =====================================================================
        # PHASE A: Configs 1-3 (Dense, Sparse, Hybrid RRF no rerank)
        # =====================================================================
        print("=" * 70, flush=True)
        print("PHASE A: Running Configs 1-3 (Dense, Sparse, Hybrid RRF)", flush=True)
        print("=" * 70, flush=True)
        t_phase_a_start = time.perf_counter()

        for idx, q_record in enumerate(queries, start=1):
            qid = str(q_record["_id"])
            if qid in phase_a_data:
                continue

            qtext = q_record["text"]
            relevant_docs = list(qrels.get(qid, set()))

            try:
                # 1. Embed query
                t0 = time.perf_counter()
                dense_vec, sparse_vec = embed_query(qtext)
                t_embed = time.perf_counter() - t0

                # 2. Dense search
                t0 = time.perf_counter()
                dense_candidates = dense_search(conn, dense_vec, top_n=TOP_N_PER_MODE, session_id=None)
                t_dense = time.perf_counter() - t0
                dense_docs = dedupe_preserve_order(
                    [chunk_to_ext[cid] for cid, _ in dense_candidates if cid in chunk_to_ext]
                )[:10]
                dense_latency_ms = (t_embed + t_dense) * 1000.0

                # 3. Sparse search
                t0 = time.perf_counter()
                sparse_candidates = score_sparse_in_memory(sparse_vec, all_sparse, top_n=TOP_N_PER_MODE)
                t_sparse = time.perf_counter() - t0
                sparse_docs = dedupe_preserve_order(
                    [chunk_to_ext[cid] for cid, _ in sparse_candidates if cid in chunk_to_ext]
                )[:10]
                sparse_latency_ms = (t_embed + t_sparse) * 1000.0

                # 4. Hybrid search
                t0 = time.perf_counter()
                fused_candidates = rrf_fuse(
                    dense_candidates[:TOP_N_PER_MODE],
                    sparse_candidates[:TOP_N_PER_MODE],
                    rrf_k=RRF_K,
                )
                t_rrf = time.perf_counter() - t0
                hybrid_docs = dedupe_preserve_order(
                    [chunk_to_ext[cid] for cid, _ in fused_candidates if cid in chunk_to_ext]
                )[:10]
                base_retrieval_time_s = t_embed + t_dense + t_sparse + t_rrf
                hybrid_latency_ms = base_retrieval_time_s * 1000.0

                phase_a_data[qid] = {
                    "qid": qid,
                    "text": qtext,
                    "relevant": relevant_docs,
                    "dense_docs": dense_docs,
                    "dense_latency_ms": dense_latency_ms,
                    "sparse_docs": sparse_docs,
                    "sparse_latency_ms": sparse_latency_ms,
                    "hybrid_docs": hybrid_docs,
                    "hybrid_latency_ms": hybrid_latency_ms,
                    "fused_candidates": [(int(cid), float(score)) for cid, score in fused_candidates],
                    "base_retrieval_time_s": base_retrieval_time_s,
                }

                if idx % 50 == 0 or idx == n_queries:
                    save_checkpoint({"phase_a": phase_a_data, "phase_b": phase_b_data, "phase_c": phase_c_data})
                    elapsed = time.perf_counter() - t_phase_a_start
                    print(f"[Phase A] [{idx:>3}/{n_queries}] {idx/n_queries*100:5.1f}% | Elapsed: {elapsed:6.1f}s", flush=True)

            except Exception as e:
                err_record = {"phase": "A", "qid": qid, "error": str(e), "timestamp": datetime.now().isoformat()}
                errors_and_retries.append(err_record)
                print(f"[ERROR in Phase A for qid={qid}]: {e}", flush=True)

        save_checkpoint({"phase_a": phase_a_data, "phase_b": phase_b_data, "phase_c": phase_c_data})
        print(f"[Phase A Done] All {len(phase_a_data)} queries completed.\n", flush=True)

        # =====================================================================
        # Pre-warm Reranker singleton for Phases B & C
        # =====================================================================
        print("[Reranker] Loading FlagReranker (BAAI/bge-reranker-v2-m3) ...", flush=True)
        t_r0 = time.perf_counter()
        get_reranker()
        print(f"[Reranker] Model loaded in {time.perf_counter() - t_r0:.2f}s\n", flush=True)

        # =====================================================================
        # PHASE B: Config 4 (Hybrid RRF + Rerank with RERANK_TOP_N=15)
        # =====================================================================
        print("=" * 70, flush=True)
        print("PHASE B: Running Config 4 (Hybrid RRF + Rerank TOP_N=15)", flush=True)
        print("=" * 70, flush=True)
        t_phase_b_start = time.perf_counter()

        for idx, q_record in enumerate(queries, start=1):
            qid = str(q_record["_id"])
            if qid in phase_b_data:
                continue

            qtext = q_record["text"]
            fused_candidates = phase_a_data[qid]["fused_candidates"]
            base_retrieval_time_s = phase_a_data[qid]["base_retrieval_time_s"]

            try:
                top_fused_chunks = fused_candidates[:15]
                candidates_for_rerank = [
                    {
                        "chunk_id": cid,
                        "rrf_score": score,
                        "chunk_text": chunk_texts.get(cid, ""),
                    }
                    for cid, score in top_fused_chunks
                    if cid in chunk_texts
                ]

                t0 = time.perf_counter()
                reranked = rerank(
                    qtext,
                    candidates_for_rerank,
                    top_k=15,
                    text_key="chunk_text",
                )
                t_rerank15 = time.perf_counter() - t0

                rerank_docs = dedupe_preserve_order(
                    [chunk_to_ext[r["chunk_id"]] for r in reranked if r["chunk_id"] in chunk_to_ext]
                )[:10]

                rerank15_latency_ms = (base_retrieval_time_s + t_rerank15) * 1000.0

                phase_b_data[qid] = {
                    "rerank15_docs": rerank_docs,
                    "rerank15_latency_ms": rerank15_latency_ms,
                    "rerank15_score_time_s": t_rerank15,
                }

                # Checkpoint every 10 queries during reranking
                if idx % 10 == 0 or idx == n_queries:
                    save_checkpoint({"phase_a": phase_a_data, "phase_b": phase_b_data, "phase_c": phase_c_data})
                    elapsed = time.perf_counter() - t_phase_b_start
                    done_count = len(phase_b_data)
                    avg_time = elapsed / (done_count if done_count else 1)
                    rem = (n_queries - done_count) * avg_time
                    print(
                        f"[Phase B (top_15)] [{done_count:>3}/{n_queries}] {done_count/n_queries*100:5.1f}% | "
                        f"Elapsed: {elapsed:6.1f}s | Avg/query: {avg_time:5.2f}s | Est. left: {rem:6.1f}s",
                        flush=True,
                    )

            except Exception as e:
                err_record = {"phase": "B", "qid": qid, "error": str(e), "timestamp": datetime.now().isoformat()}
                errors_and_retries.append(err_record)
                print(f"[ERROR in Phase B for qid={qid}]: {e}", flush=True)

        save_checkpoint({"phase_a": phase_a_data, "phase_b": phase_b_data, "phase_c": phase_c_data})
        print(f"[Phase B Done] All {len(phase_b_data)} queries completed.\n", flush=True)

        # =====================================================================
        # PHASE C: Config 5 (Hybrid RRF + Rerank with RERANK_TOP_N=8)
        # =====================================================================
        print("=" * 70, flush=True)
        print("PHASE C: Running Config 5 (Hybrid RRF + Rerank TOP_N=8)", flush=True)
        print("=" * 70, flush=True)
        t_phase_c_start = time.perf_counter()

        for idx, q_record in enumerate(queries, start=1):
            qid = str(q_record["_id"])
            if qid in phase_c_data:
                continue

            qtext = q_record["text"]
            fused_candidates = phase_a_data[qid]["fused_candidates"]
            base_retrieval_time_s = phase_a_data[qid]["base_retrieval_time_s"]

            try:
                top_fused_chunks = fused_candidates[:8]
                candidates_for_rerank = [
                    {
                        "chunk_id": cid,
                        "rrf_score": score,
                        "chunk_text": chunk_texts.get(cid, ""),
                    }
                    for cid, score in top_fused_chunks
                    if cid in chunk_texts
                ]

                t0 = time.perf_counter()
                reranked = rerank(
                    qtext,
                    candidates_for_rerank,
                    top_k=8,
                    text_key="chunk_text",
                )
                t_rerank8 = time.perf_counter() - t0

                rerank_docs = dedupe_preserve_order(
                    [chunk_to_ext[r["chunk_id"]] for r in reranked if r["chunk_id"] in chunk_to_ext]
                )[:10]

                rerank8_latency_ms = (base_retrieval_time_s + t_rerank8) * 1000.0

                phase_c_data[qid] = {
                    "rerank8_docs": rerank_docs,
                    "rerank8_latency_ms": rerank8_latency_ms,
                    "rerank8_score_time_s": t_rerank8,
                }

                # Checkpoint every 10 queries
                if idx % 10 == 0 or idx == n_queries:
                    save_checkpoint({"phase_a": phase_a_data, "phase_b": phase_b_data, "phase_c": phase_c_data})
                    elapsed = time.perf_counter() - t_phase_c_start
                    done_count = len(phase_c_data)
                    avg_time = elapsed / (done_count if done_count else 1)
                    rem = (n_queries - done_count) * avg_time
                    print(
                        f"[Phase C (top_8)] [{done_count:>3}/{n_queries}] {done_count/n_queries*100:5.1f}% | "
                        f"Elapsed: {elapsed:6.1f}s | Avg/query: {avg_time:5.2f}s | Est. left: {rem:6.1f}s",
                        flush=True,
                    )

            except Exception as e:
                err_record = {"phase": "C", "qid": qid, "error": str(e), "timestamp": datetime.now().isoformat()}
                errors_and_retries.append(err_record)
                print(f"[ERROR in Phase C for qid={qid}]: {e}", flush=True)

        save_checkpoint({"phase_a": phase_a_data, "phase_b": phase_b_data, "phase_c": phase_c_data})
        print(f"[Phase C Done] All {len(phase_c_data)} queries completed.\n", flush=True)

        # =====================================================================
        # STEP 2: Compute Metrics & Latencies
        # =====================================================================
        print("=" * 70, flush=True)
        print("STEP 2: Computing Metrics and Latency Statistics", flush=True)
        print("=" * 70, flush=True)

        dense_rows = []
        sparse_rows = []
        hybrid_rows = []
        rerank15_rows = []
        rerank8_rows = []

        dense_latencies = []
        sparse_latencies = []
        hybrid_latencies = []
        rerank15_latencies = []
        rerank8_latencies = []

        per_query_full_records = []

        for q_record in queries:
            qid = str(q_record["_id"])
            a = phase_a_data[qid]
            b = phase_b_data[qid]
            c = phase_c_data[qid]
            rel_set = set(a["relevant"])

            dense_rows.append({"retrieved": a["dense_docs"], "relevant": rel_set})
            sparse_rows.append({"retrieved": a["sparse_docs"], "relevant": rel_set})
            hybrid_rows.append({"retrieved": a["hybrid_docs"], "relevant": rel_set})
            rerank15_rows.append({"retrieved": b["rerank15_docs"], "relevant": rel_set})
            rerank8_rows.append({"retrieved": c["rerank8_docs"], "relevant": rel_set})

            dense_latencies.append(a["dense_latency_ms"])
            sparse_latencies.append(a["sparse_latency_ms"])
            hybrid_latencies.append(a["hybrid_latency_ms"])
            rerank15_latencies.append(b["rerank15_latency_ms"])
            rerank8_latencies.append(c["rerank8_latency_ms"])

            per_query_full_records.append({
                "qid": qid,
                "text": a["text"],
                "relevant_docs": a["relevant"],
                "dense": {"retrieved": a["dense_docs"], "latency_ms": a["dense_latency_ms"]},
                "sparse": {"retrieved": a["sparse_docs"], "latency_ms": a["sparse_latency_ms"]},
                "hybrid": {"retrieved": a["hybrid_docs"], "latency_ms": a["hybrid_latency_ms"]},
                "hybrid_rerank_15": {"retrieved": b["rerank15_docs"], "latency_ms": b["rerank15_latency_ms"]},
                "hybrid_rerank_8": {"retrieved": c["rerank8_docs"], "latency_ms": c["rerank8_latency_ms"]},
            })

        configs_data = [
            ("1. Dense only", dense_rows, dense_latencies, None),
            ("2. Sparse only", sparse_rows, sparse_latencies, None),
            ("3. Hybrid RRF (no rerank)", hybrid_rows, hybrid_latencies, None),
            ("4. Hybrid RRF + rerank (top_n=15)", rerank15_rows, rerank15_latencies, 15),
            ("5. Hybrid RRF + rerank (top_n=8)", rerank8_rows, rerank8_latencies, 8),
        ]

        summary_rows = []
        for config_name, eval_rows, latencies, r_top_n in configs_data:
            m = compute_config_metrics(eval_rows)
            mean_lat = float(np.mean(latencies))
            p95_lat = float(np.percentile(latencies, 95))

            row_dict = {
                "config": config_name,
                "rerank_top_n": r_top_n,
                "recall_at_5": m["recall_at_5"],
                "recall_at_10": m["recall_at_10"],
                "mrr": m["mrr"],
                "ndcg_at_5": m["ndcg_at_5"],
                "ndcg_at_10": m["ndcg_at_10"],
                "latency_mean_ms": mean_lat,
                "latency_p95_ms": p95_lat,
            }
            summary_rows.append(row_dict)

        # Print formatted summary table
        col_w = {
            "config": 36,
            "r5": 10,
            "r10": 10,
            "mrr": 10,
            "n5": 10,
            "n10": 10,
            "mean_ms": 14,
            "p95_ms": 14,
        }
        total_w = sum(col_w.values()) + 7
        print("=" * total_w, flush=True)
        print(f"SciFact Retrieval Evaluation Matrix ({n_queries} queries)", flush=True)
        print("=" * total_w, flush=True)
        header_str = (
            f"{'Configuration':<{col_w['config']}} "
            f"{'Recall@5':>{col_w['r5']}} "
            f"{'Recall@10':>{col_w['r10']}} "
            f"{'MRR':>{col_w['mrr']}} "
            f"{'nDCG@5':>{col_w['n5']}} "
            f"{'nDCG@10':>{col_w['n10']}} "
            f"{'Mean Lat (ms)':>{col_w['mean_ms']}} "
            f"{'p95 Lat (ms)':>{col_w['p95_ms']}}"
        )
        print(header_str, flush=True)
        print("-" * total_w, flush=True)

        for sr in summary_rows:
            line_str = (
                f"{sr['config']:<{col_w['config']}} "
                f"{sr['recall_at_5']:>{col_w['r5']}.4f} "
                f"{sr['recall_at_10']:>{col_w['r10']}.4f} "
                f"{sr['mrr']:>{col_w['mrr']}.4f} "
                f"{sr['ndcg_at_5']:>{col_w['n5']}.4f} "
                f"{sr['ndcg_at_10']:>{col_w['n10']}.4f} "
                f"{sr['latency_mean_ms']:>{col_w['mean_ms']}.1f} "
                f"{sr['latency_p95_ms']:>{col_w['p95_ms']}.1f}"
            )
            print(line_str, flush=True)
        print("=" * total_w + "\n", flush=True)

        # =====================================================================
        # STEP 3: Save results to JSON and CSV
        # =====================================================================
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_filename = RESULTS_DIR / f"scifact_eval_{timestamp}.json"
        csv_filename = RESULTS_DIR / f"scifact_eval_{timestamp}.csv"

        final_payload = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "dataset": "BEIR SciFact test split",
                "queries_path": str(TEST_QUERIES_PATH.relative_to(REPO_ROOT)),
                "qrels_path": str(QRELS_PATH.relative_to(REPO_ROOT)),
                "n_queries": n_queries,
                "corpus_documents_count": step0_info["doc_count"],
                "corpus_chunks_count": step0_info["chunk_count"],
                "model_names": {
                    "dense_embedding_model": "BAAI/bge-m3",
                    "sparse_model": "BAAI/bge-m3 lexical weights (SPLADE-style)",
                    "cross_encoder_reranker": "BAAI/bge-reranker-v2-m3",
                },
                "retrieval_parameters": {
                    "candidate_pool_size": TOP_N_PER_MODE,
                    "rrf_k": RRF_K,
                    "top_k_evaluation_cutoff": 10,
                },
                "errors_and_retries_count": len(errors_and_retries),
            },
            "step_0_integrity_checks": step0_info,
            "summary_table": summary_rows,
            "errors_and_retries": errors_and_retries,
            "per_query_results": per_query_full_records,
        }

        with open(json_filename, "w", encoding="utf-8") as f:
            json.dump(final_payload, f, indent=2)
        print(f"[Saved Output JSON] {json_filename}", flush=True)

        # Save summary CSV
        with open(csv_filename, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "config",
                    "rerank_top_n",
                    "recall_at_5",
                    "recall_at_10",
                    "mrr",
                    "ndcg_at_5",
                    "ndcg_at_10",
                    "latency_mean_ms",
                    "latency_p95_ms",
                ],
            )
            writer.writeheader()
            for sr in summary_rows:
                writer.writerow(sr)
        print(f"[Saved Output CSV] {csv_filename}\n", flush=True)

        # Also save checkpoint removal or archive once successfully completed
        if CHECKPOINT_PATH.exists():
            archive_path = RESULTS_DIR / f"scifact_eval_checkpoint_completed_{timestamp}.json"
            CHECKPOINT_PATH.replace(archive_path)
            print(f"[Checkpoint] Archived completed checkpoint to {archive_path.name}", flush=True)

        print("[FINISHED] Evaluation matrix run successfully completed.", flush=True)

    finally:
        conn.close()


if __name__ == "__main__":
    run_evaluation_matrix()
