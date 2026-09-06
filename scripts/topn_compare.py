"""
End-to-end quality comparison: RERANK_TOP_N = 15 vs 8 vs 5
Session: e19b6ed0-f922-5ab0-ab3b-3a5e409145af  (Irany2026, 43 chunks)

Run inside rag-app container:
    docker exec rag-app python scripts/topn_compare.py

Strategy: retrieval is run ONCE per query (expensive embed step shared).
RRF fusion produces a ranked list; we then slice top-N, rerank, generate — 3x per query.
Total Groq API calls: 5 queries × 3 configs = 15 calls.
"""
import os, sys, time, json, textwrap
sys.path.insert(0, "/app")

# ── imports ─────────────────────────────────────────────────────────────────
from src.retrieve.hybrid_retriever import (
    embed_query, dense_search, fetch_all_sparse_vectors,
    sparse_dot_product, rrf_fuse, fetch_chunk_details, get_connection,
    TOP_N_PER_MODE,
)
from src.rerank.reranker import rerank
from src.generate.generator import generate
from src.generate.prompt_builder import SYSTEM_PROMPT, RetrievedChunk, build_prompt
from src.generate.config import GROQ_ACTIVE_MODEL

SESSION_ID = "e19b6ed0-f922-5ab0-ab3b-3a5e409145af"
TOP_N_CONFIGS = [15, 8, 5]
FINAL_K = 5          # chunks passed to the LLM (matches /query default)
RETRIEVAL_POOL = 25  # pull top-25 from RRF so all three configs have candidates

# ── 5 diverse queries ────────────────────────────────────────────────────────
QUERIES = [
    {
        "id": "Q1",
        "text": (
            "What three factors does the Irany et al. framework identify "
            "as determining the quality of RAG-generated answers?"
        ),
        "note": "Known-correct: Abstract chunk 528 is the primary grounding source.",
    },
    {
        "id": "Q2",
        "text": (
            "What embedding model and vector store does the framework use "
            "for document ingestion and semantic retrieval?"
        ),
        "note": "Should ground to Abstract / methodology; Titan Text Embeddings V2 + OpenSearch.",
    },
    {
        "id": "Q3",
        "text": (
            "How does claim-level grounding evaluation work, and why does "
            "separating the answer-generation model from the judge model "
            "reduce self-evaluation bias?"
        ),
        "note": "Should ground to IV-C Prompt Design for Grounding Evaluation section.",
    },
    {
        "id": "Q4",
        "text": (
            "What are the stated limitations of the study and what future work "
            "directions are proposed in the conclusion?"
        ),
        "note": "Should ground specifically to VI Conclusion (chunk 568 / 566).",
    },
    {
        "id": "Q5",
        "text": (
            "How many queries were evaluated, how many evidence chunks were "
            "retrieved and reranked in total, and what percentage of generated "
            "claims were grounded in the evidence?"
        ),
        "note": "Should ground to Abstract results section (chunk 528) — specific numbers.",
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────
def hr(ch="═", n=72): print(ch * n)

def retrieve_candidates(query: str, conn):
    """Run embed+dense+sparse+RRF; return full fused list with chunk details."""
    t0 = time.perf_counter()
    dense_vec, sparse_vec = embed_query(query)
    dense_results = dense_search(conn, dense_vec, top_n=TOP_N_PER_MODE,
                                  session_id=SESSION_ID)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, sparse_vector FROM chunks "
            "WHERE session_id IS NOT DISTINCT FROM %s", (SESSION_ID,),
        )
        all_sparse = {row[0]: row[1] for row in cur.fetchall()}
    scored = [(cid, sparse_dot_product(sparse_vec, sv or {}))
              for cid, sv in all_sparse.items()]
    scored.sort(key=lambda x: x[1], reverse=True)
    sparse_results = scored[:TOP_N_PER_MODE]
    fused = rrf_fuse(dense_results, sparse_results)

    top_ids = [cid for cid, _ in fused[:RETRIEVAL_POOL]]
    details = fetch_chunk_details(conn, top_ids)
    t_retrieve = time.perf_counter() - t0

    candidates_full = []
    for cid, rrf_score in fused[:RETRIEVAL_POOL]:
        d = details.get(cid)
        if d is None:
            continue
        candidates_full.append({
            "chunk_id":   cid,
            "rrf_score":  rrf_score,
            "chunk_text": d["chunk_text"],
            "heading":    d.get("heading", ""),
            "doc_title":  d.get("doc_title", ""),
            "filepath":   d.get("filepath", ""),
        })
    return candidates_full, t_retrieve


def run_pipeline(query: str, candidates_pool: list, top_n: int):
    """Slice pool to top_n, rerank to FINAL_K, generate. Return timing + outputs."""
    pool = candidates_pool[:top_n]

    # ── Rerank ──
    t0 = time.perf_counter()
    reranked = rerank(query, pool, top_k=FINAL_K, text_key="chunk_text")
    t_rerank = time.perf_counter() - t0

    if not reranked:
        return {
            "top_n": top_n, "t_rerank": t_rerank, "t_generate": 0.0,
            "t_total": t_rerank,
            "chunk_ids": [], "rerank_scores": [],
            "answer": "REFUSAL — no chunks after rerank",
            "backend": None,
        }

    chunks = [
        RetrievedChunk(
            chunk_id=r["chunk_id"], doc_title=r["doc_title"],
            heading=r.get("heading"), filepath=r["filepath"],
            content=r["chunk_text"],
            score=r.get("rerank_score", r.get("rrf_score")),
        )
        for r in reranked
    ]
    prompt = build_prompt(query, chunks)

    # ── Generate ──
    t0 = time.perf_counter()
    answer, backend = generate(prompt, system=SYSTEM_PROMPT, query_summary=query)
    t_generate = time.perf_counter() - t0

    return {
        "top_n":          top_n,
        "t_rerank":       t_rerank,
        "t_generate":     t_generate,
        "t_total":        t_rerank + t_generate,
        "chunk_ids":      [r["chunk_id"] for r in reranked],
        "rerank_scores":  [round(r.get("rerank_score", 0), 4) for r in reranked],
        "answer":         answer,
        "backend":        backend,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
hr("═")
print(f"END-TO-END QUALITY COMPARISON: TOP_N = {TOP_N_CONFIGS}")
print(f"Session: {SESSION_ID}   FINAL_K={FINAL_K}   Backend=Groq ({GROQ_ACTIVE_MODEL})")
hr("═")
print()

conn = get_connection()
all_results = []   # list of {query_id, query_text, t_retrieve, runs: [{top_n, ...}]}

for qi, q in enumerate(QUERIES, 1):
    hr("─")
    print(f"\n{'█'*3} {q['id']}: {q['text']}")
    print(f"     Note: {q['note']}")
    hr("─")

    # ── Single retrieval shared across all TOP_N configs ──
    print(f"\n  [Retrieve] embedding + RRF (pool={RETRIEVAL_POOL})…", flush=True)
    candidates_pool, t_retrieve = retrieve_candidates(q["text"], conn)
    print(f"  [Retrieve] done in {t_retrieve:.2f}s → {len(candidates_pool)} candidates")
    print(f"  [Retrieve] RRF top-{RETRIEVAL_POOL} chunk_ids: "
          f"{[c['chunk_id'] for c in candidates_pool[:RETRIEVAL_POOL]]}")

    runs = []
    for top_n in TOP_N_CONFIGS:
        print(f"\n  ── TOP_N={top_n} ──────────────────────────────────────────")
        r = run_pipeline(q["text"], candidates_pool, top_n)
        runs.append(r)
        print(f"  t_rerank={r['t_rerank']:.2f}s  t_generate={r['t_generate']:.2f}s  "
              f"t_total={r['t_total']:.2f}s  backend={r['backend']}")
        print(f"  chunk_ids kept: {r['chunk_ids']}")
        print(f"  rerank_scores:  {r['rerank_scores']}")
        print(f"  ANSWER:")
        for line in textwrap.wrap(r["answer"], width=70):
            print(f"    {line}")

    all_results.append({"q": q, "t_retrieve": t_retrieve, "runs": runs})
    print()

conn.close()

# ─────────────────────────────────────────────────────────────────────────────
# COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────
hr("═")
print("COMPARISON TABLE")
hr("═")

# Header
print(f"\n{'Query':<4} {'TOP_N':>5}  {'t_rerank':>9}  {'t_gen':>6}  {'t_total':>7}  "
      f"{'chunk_ids (top-5 after rerank)':<45}  {'vs TOP_N=15'}")
print("-" * 110)

for entry in all_results:
    q = entry["q"]
    baseline_run = entry["runs"][0]   # top_n=15
    baseline_ids = set(baseline_run["chunk_ids"])

    for run in entry["runs"]:
        run_ids = set(run["chunk_ids"])
        if run["top_n"] == 15:
            vs_str = "─ baseline ─"
        else:
            shared   = run_ids & baseline_ids
            dropped  = baseline_ids - run_ids
            new_in   = run_ids - baseline_ids
            vs_str   = (f"shared={len(shared)}/5"
                        + (f"  DROPPED={sorted(dropped)}" if dropped else "")
                        + (f"  NEW={sorted(new_in)}"      if new_in  else ""))

        print(f"{q['id']:<4} {run['top_n']:>5}  {run['t_rerank']:>9.2f}  "
              f"{run['t_generate']:>6.2f}  {run['t_total']:>7.2f}  "
              f"{str(run['chunk_ids']):<45}  {vs_str}")
    print()

# ─────────────────────────────────────────────────────────────────────────────
# DROPPED CHUNK ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
hr("═")
print("DROPPED CHUNK ANALYSIS  (chunks kept by TOP_N=15 but lost by smaller configs)")
hr("═")
print()

for entry in all_results:
    q = entry["q"]
    baseline_ids = set(entry["runs"][0]["chunk_ids"])   # top_n=15
    for run in entry["runs"][1:]:                        # top_n=8, top_n=5
        dropped = baseline_ids - set(run["chunk_ids"])
        if dropped:
            print(f"  {q['id']} TOP_N={run['top_n']}: dropped chunk_ids {sorted(dropped)}")
        else:
            print(f"  {q['id']} TOP_N={run['top_n']}: NO chunks dropped — identical set")

print()

# ─────────────────────────────────────────────────────────────────────────────
# TIMING SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
hr("═")
print("TIMING SUMMARY (rerank only, across all 5 queries)")
hr("═")
print()
for top_n in TOP_N_CONFIGS:
    times = [e["runs"][i]["t_rerank"] for e in all_results
             for i, tn in enumerate(TOP_N_CONFIGS) if tn == top_n]
    avg = sum(times) / len(times)
    print(f"  TOP_N={top_n}: times={[round(t,2) for t in times]}  "
          f"avg={avg:.2f}s  total_for_5q={sum(times):.2f}s")

print()
print("Done.")
