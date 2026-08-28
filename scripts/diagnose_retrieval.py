import json
import os
import sys
sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/app")
import psycopg2

from src.retrieve.hybrid_retriever import (
    hybrid_retrieve,
    get_connection,
    dense_search,
    sparse_search,
    rrf_fuse,
    embed_query,
    fetch_chunk_details
)
from src.rerank.reranker import rerank

with open("eval/session_map.json", "r", encoding="utf-8") as f:
    session_map = json.load(f)

queries_to_test = [
    {
        "id": "1 (REFUSED)",
        "session_key": "Irany2026",
        "query": "What three factors does the Irany et al. framework use?",
    },
    {
        "id": "2 (REFUSED)",
        "session_key": "Irany2026",
        "query": "what Irany2026 paper is more focused about",
    },
    {
        "id": "3 (REFUSED/INTERMITTENT)",
        "session_key": "Caruzzo2026",
        "query": "What is deceptive grounding?",
    },
    {
        "id": "Comparison 1 (SUCCESS)",
        "session_key": "Yu2024",
        "query": "What three-part structure does Yu et al. use to evaluate RAG?",
    },
    {
        "id": "Comparison 2 (SUCCESS)",
        "session_key": "Song2026",
        "query": "What is CAR's central argument?",
    },
    {
        "id": "Comparison 3 (SUCCESS)",
        "session_key": "Wallat2024",
        "query": "Why do Wallat et al. argue that citation correctness and faithfulness are distinct?",
    },
]

conn = get_connection()

for item in queries_to_test:
    session_info = session_map[item["session_key"]]
    session_id = session_info["session_id"]
    query = item["query"]
    
    print("=" * 100)
    print(f"TEST: {item['id']}")
    print(f"Session: {item['session_key']} | UUID: {session_id}")
    print(f"Paper Title: {session_info['title']}")
    print(f"Query: '{query}'")
    print("-" * 100)
    
    # Run embed + dense + sparse + RRF directly to show individual component ranks
    dense_vec, sparse_vec = embed_query(query)
    dense_results = dense_search(conn, dense_vec, session_id=session_id)
    sparse_results = sparse_search(conn, sparse_vec, session_id=session_id)
    fused = rrf_fuse(dense_results, sparse_results)
    
    retrieved = hybrid_retrieve(query, top_k=15, conn=conn, session_id=session_id)
    
    print(f"\n>>> TOP-10 PRE-RERANK CANDIDATES (RRF Fused, top-15 retrieved pool count={len(retrieved)}) <<<")
    for i, r in enumerate(retrieved[:10], start=1):
        dense_rank = next((idx for idx, (cid, dist) in enumerate(dense_results, 1) if cid == r['chunk_id']), None)
        dense_dist = next((dist for cid, dist in dense_results if cid == r['chunk_id']), None)
        sparse_rank = next((idx for idx, (cid, sc) in enumerate(sparse_results, 1) if cid == r['chunk_id']), None)
        sparse_sc = next((sc for cid, sc in sparse_results if cid == r['chunk_id']), None)
        
        dense_str = f"{dense_dist:.4f}" if dense_dist is not None else "N/A"
        sparse_str = f"{sparse_sc:.4f}" if sparse_sc is not None else "N/A"
        print(f"[{i:2d}] chunk_id={r['chunk_id']:<5} | RRF={r['rrf_score']:.5f} | DenseRank={dense_rank} (dist={dense_str}) | SparseRank={sparse_rank} (score={sparse_str})")
        print(f"     Heading:  {r.get('heading')}")
        print(f"     Filepath: {r.get('filepath')}")
        snippet = r['chunk_text'][:200].replace('\n', ' ')
        print(f"     Snippet:  {snippet}...")
        
    # Rerank top-5
    reranked = rerank(query, retrieved, top_k=5, text_key="chunk_text")
    print(f"\n>>> TOP-5 POST-RERANK CANDIDATES (BGE-Reranker-v2-m3) <<<")
    for i, r in enumerate(reranked, start=1):
        pre_rank = next(idx for idx, x in enumerate(retrieved, 1) if x['chunk_id']==r['chunk_id'])
        print(f"[{i:2d}] chunk_id={r['chunk_id']:<5} | RerankScore={r['rerank_score']:.5f} (Pre-Rerank Rank={pre_rank})")
        print(f"     Heading:  {r.get('heading')}")
        print(f"     Filepath: {r.get('filepath')}")
        snippet = r['chunk_text'][:300].replace('\n', ' ')
        print(f"     Snippet:  {snippet}...")
    print("\n")

# Additional check: List all chunks in Irany2026 and Caruzzo2026 to see their headings and chunk count
print("=" * 100)
print("CORPUS AUDIT: Irany2026 Chunks in Database")
print("=" * 100)
with conn.cursor() as cur:
    cur.execute("SELECT id, heading, substring(chunk_text from 1 for 120) FROM chunks WHERE session_id = %s ORDER BY id", (session_map["Irany2026"]["session_id"],))
    for row in cur.fetchall():
        print(f"chunk_id={row[0]:<5} | heading={row[1]!r:<40} | snippet={row[2].replace(chr(10), ' ')}")

print("\n" + "=" * 100)
print("CORPUS AUDIT: Caruzzo2026 Chunks in Database (Sample with 'deceptive' or Abstract/Intro)")
print("=" * 100)
with conn.cursor() as cur:
    cur.execute("SELECT id, heading, substring(chunk_text from 1 for 150) FROM chunks WHERE session_id = %s AND (chunk_text ILIKE '%%deceptive%%' OR heading ILIKE '%%abstract%%' OR heading ILIKE '%%intro%%') ORDER BY id", (session_map["Caruzzo2026"]["session_id"],))
    for row in cur.fetchall():
        print(f"chunk_id={row[0]:<5} | heading={row[1]!r:<40} | snippet={row[2].replace(chr(10), ' ')}")

conn.close()
