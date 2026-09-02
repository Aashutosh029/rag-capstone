"""
Reranker latency benchmark — measurement-only, no production changes.
Run inside the Docker container:
    docker exec rag-app python scripts/rerank_bench.py
"""
import os
import sys
import time

import psycopg2
import psycopg2.extras
import torch
from FlagEmbedding import FlagReranker
from transformers import AutoTokenizer

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
QUERY      = ("What three factors does the Irany et al. framework identify "
              "as determining the quality of RAG-generated answers?")
SESSION_ID = "e19b6ed0-f922-5ab0-ab3b-3a5e409145af"
MODEL_NAME = "BAAI/bge-reranker-v2-m3"
REPS       = 3          # repetitions per config for min/median/max
RERANK_TOP_N = 15       # must match production RERANK_TOP_N

DB_DSN = os.environ.get(
    "DATABASE_URL",
    "postgresql://rag:devpass@host.docker.internal:5432/rag_capstone",
)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 0 — Fetch the SAME 15 candidate chunks the production pipeline returned
# ─────────────────────────────────────────────────────────────────────────────
# We re-run the hybrid retrieval logic (embed + dense + sparse + RRF) to get
# the exact same candidate set, then take the top-15.
print("=" * 70)
print("STEP 0: Reproducing the production candidate set from the DB")
print("=" * 70)

# Import production retrieval functions directly
sys.path.insert(0, "/app")
from src.retrieve.hybrid_retriever import (
    embed_query, dense_search, fetch_all_sparse_vectors,
    sparse_dot_product, rrf_fuse, fetch_chunk_details,
    get_connection, TOP_N_PER_MODE,
)

conn = get_connection()
t0 = time.perf_counter()
dense_vec, sparse_vec = embed_query(QUERY)
dense_results = dense_search(conn, dense_vec, top_n=TOP_N_PER_MODE, session_id=SESSION_ID)

with conn.cursor() as cur:
    cur.execute(
        "SELECT id, sparse_vector FROM chunks WHERE session_id IS NOT DISTINCT FROM %s",
        (SESSION_ID,),
    )
    all_sparse = {row[0]: row[1] for row in cur.fetchall()}

scored = [
    (cid, sparse_dot_product(sparse_vec, sv or {}))
    for cid, sv in all_sparse.items()
]
scored.sort(key=lambda x: x[1], reverse=True)
sparse_results = scored[:TOP_N_PER_MODE]

fused = rrf_fuse(dense_results, sparse_results)
top_ids = [cid for cid, _ in fused[:RERANK_TOP_N]]
details = fetch_chunk_details(conn, top_ids)
conn.close()

# Build candidates list in RRF-fusion order (matches production exactly)
candidates = []
for cid, rrf_score in fused[:RERANK_TOP_N]:
    d = details.get(cid)
    if d is None:
        continue
    candidates.append({
        "chunk_id":   cid,
        "rrf_score":  rrf_score,
        "chunk_text": d["chunk_text"],
        "heading":    d.get("heading", ""),
    })

print(f"Candidate set: {len(candidates)} chunks  (retrieval took {time.perf_counter()-t0:.2f}s)")
print()

pairs = [[QUERY, c["chunk_text"]] for c in candidates]

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Token-length audit using the reranker's own tokenizer
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("STEP 1: Token lengths of candidate chunks (post-tokenization)")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def pair_token_len(q, text):
    """Token count for the [CLS] q [SEP] text [SEP] sequence."""
    return len(tokenizer(q, text, add_special_tokens=True)["input_ids"])

token_lens = []
for i, c in enumerate(candidates):
    tl = pair_token_len(QUERY, c["chunk_text"])
    token_lens.append(tl)
    print(f"  [{i+1:2d}] chunk_id={c['chunk_id']}  chars={len(c['chunk_text']):5d}"
          f"  tokens={tl:4d}  heading={c['heading']!r:.50s}")

sorted_lens = sorted(enumerate(token_lens), key=lambda x: x[1], reverse=True)
print()
print("  Top-3 longest pairs (tokens):")
for rank, (idx, tl) in enumerate(sorted_lens[:3], 1):
    print(f"    #{rank}: candidate[{idx+1}]  tokens={tl}"
          f"  (truncated at max_length=256? {'YES' if tl>256 else 'no'})"
          f"  (truncated at max_length=128? {'YES' if tl>128 else 'no'})")
print()

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Load reranker ONCE (warm-model behaviour, matching production)
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("STEP 2: Loading FlagReranker singleton once (warm-model baseline)")
print("=" * 70)
_load_start = time.perf_counter()
_reranker = FlagReranker(MODEL_NAME, use_fp16=False, device="cpu")
print(f"  Model loaded in {time.perf_counter() - _load_start:.2f}s  (NOT counted in benchmark times)")
print()

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Benchmark helper
# ─────────────────────────────────────────────────────────────────────────────
def run_config(label, model, pairs, normalize, max_length, n_threads, reps=REPS):
    torch.set_num_threads(n_threads)
    times = []
    all_scores = []
    for rep in range(reps):
        t0 = time.perf_counter()
        scores = model.compute_score(pairs, normalize=normalize, max_length=max_length)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        if rep == 0:
            all_scores = scores if isinstance(scores, list) else [scores]
    times.sort()
    mid = len(times) // 2
    return {
        "label":    label,
        "min":      times[0],
        "median":   times[mid],
        "max":      times[-1],
        "scores":   all_scores,
        "threads":  n_threads,
    }

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Run all configs
# ─────────────────────────────────────────────────────────────────────────────
configs = [
    # (label,                         max_length, fp16,  threads)
    ("a. BASELINE ml=512 fp32 t=4",   512,        False, 4),
    ("b. ml=256   fp32 t=4",          256,        False, 4),
    ("c. ml=128   fp32 t=4",          128,        False, 4),
    ("d. ml=512   fp32 t=8",          512,        False, 8),
    ("e. ml=256   fp32 t=8",          256,        False, 8),
    ("f. ml=512   fp16 t=4",          512,        True,  4),
]

print("=" * 70)
print(f"STEP 3: Running {REPS} reps per config  (15 pairs each)")
print("=" * 70)
print()

results = []
for label, max_length, use_fp16, n_threads in configs:
    # For fp16 config, reload the model with use_fp16=True
    if use_fp16:
        print(f"  Loading fp16 model variant for config {label!r} ...")
        model = FlagReranker(MODEL_NAME, use_fp16=True, device="cpu")
    else:
        model = _reranker

    print(f"  Running {label!r}  ...")
    result = run_config(label, model, pairs, normalize=True,
                        max_length=max_length, n_threads=n_threads)
    results.append(result)

    print(f"    min={result['min']:.3f}s  median={result['median']:.3f}s  max={result['max']:.3f}s")
    print(f"    Scores (all 15, in RRF order): {[round(s, 4) for s in result['scores']]}")
    print()

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Rank-order comparison vs. baseline
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("STEP 4: Score comparison vs. BASELINE (config a)")
print("=" * 70)
print()

baseline = results[0]
baseline_ranking = sorted(range(len(baseline["scores"])),
                           key=lambda i: baseline["scores"][i], reverse=True)
baseline_top5 = baseline_ranking[:5]

print(f"Baseline top-5 rank order (candidate indices): {[i+1 for i in baseline_top5]}")
print(f"Baseline top-5 scores: {[round(baseline['scores'][i], 4) for i in baseline_top5]}")
print()

def rank_order(scores, n=5):
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Summary table
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("SUMMARY TABLE")
print("=" * 70)
header = f"{'Config':<32} {'median':>8} {'min':>8} {'max':>8}  {'top5_match':>11}  {'speedup':>7}"
print(header)
print("-" * len(header))

for r in results:
    top5 = rank_order(r["scores"])
    match = (top5 == baseline_top5)
    speedup = baseline["median"] / r["median"] if r["median"] > 0 else float("inf")
    match_str = "YES ✓" if match else f"NO  (got {[i+1 for i in top5]})"
    print(f"{r['label']:<32} {r['median']:>8.3f} {r['min']:>8.3f} {r['max']:>8.3f}  {match_str:<13}  {speedup:>6.2f}x")

print()
print(f"All times in seconds.  Threads column: torch intra-op threads.")
print(f"fp16 on CPU: emulated (no AVX512-FP16); speedup may be negative.")
print(f"Baseline median: {baseline['median']:.3f}s")
