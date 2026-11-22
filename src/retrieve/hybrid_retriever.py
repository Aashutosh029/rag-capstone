"""
Phase 2: Hybrid retrieval — dense (pgvector cosine) + sparse (Python dot
product over BGE-M3 lexical weights), fused via Reciprocal Rank Fusion (RRF).

Design notes:
- Dense candidates come from pgvector's HNSW index (<=> cosine distance op).
- Sparse candidates are scored against ALL chunks in Python, not just the
  dense top-N — a chunk with a strong exact-term match but weak dense
  similarity would otherwise never surface. At this corpus size (527 chunks)
  this costs sub-millisecond; revisit only if corpus scales past a few
  thousand chunks (P6 scaling target caps well below that).
- RRF (not weighted score averaging) because dense cosine scores and sparse
  dot-product scores live on different, incomparable scales — rank fusion
  sidesteps that without needing score normalization.

Run standalone for testing: python -m src.retrieve.hybrid_retriever "how do I add a path parameter"
"""
import os
import sys
import time

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv
from FlagEmbedding import BGEM3FlagModel

load_dotenv()

DB_DSN = os.environ.get(
    "DATABASE_URL", "postgresql://rag:devpass@localhost:5432/rag_capstone"
)

TOP_N_PER_MODE = 20  # candidates pulled from each retrieval mode before fusion
RRF_K = 60  # standard constant from the original RRF paper (Cormack et al. 2009)

_model = None  # lazy-loaded singleton so we don't reload BGE-M3 per call

# Module-level singleton audit — printed once when this module is first imported.
print("[TIMING][STARTUP] hybrid_retriever loaded — BGE-M3 is a lazy singleton (get_model()), "
      "instantiated once on first embed_query() call and reused thereafter. "
      "NOT re-loaded per request.")


def get_model() -> BGEM3FlagModel:
    global _model
    if _model is None:
        _model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)
    return _model


def get_connection():
    return psycopg2.connect(DB_DSN)


def embed_query(query: str):
    """Returns (dense_vector: list[float], sparse_vector: dict[str, float])."""
    model = get_model()
    output = model.encode(
        [query],
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    dense = output["dense_vecs"][0].tolist()
    sparse_raw = output["lexical_weights"][0]
    sparse = {str(k): float(v) for k, v in sparse_raw.items()}
    return dense, sparse


def dense_search(conn, dense_query_vec, top_n=TOP_N_PER_MODE, session_id=None):
    """Returns list of (chunk_id, distance) ordered by ascending cosine distance.

    session_id=None  → base corpus only (WHERE session_id IS NULL)
    session_id=<uuid> → that session's chunks only

    Uses IS NOT DISTINCT FROM rather than = so that NULL matches NULL
    (standard SQL: NULL = NULL evaluates to NULL, not TRUE).
    """
    vec_str = "[" + ",".join(str(x) for x in dense_query_vec) + "]"
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, dense_vector <=> %s::vector AS distance
            FROM chunks
            WHERE session_id IS NOT DISTINCT FROM %s
            ORDER BY distance
            LIMIT %s
            """,
            (vec_str, session_id, top_n),
        )
        return cur.fetchall()  # [(id, distance), ...]


def fetch_all_sparse_vectors(conn, session_id=None):
    """Returns {chunk_id: {token_id_str: weight}} scoped to session_id.

    session_id=None  → base corpus only (WHERE session_id IS NULL)
    session_id=<uuid> → that session's chunks only

    Critical: without this filter, Python-side sparse scoring would include
    all session chunks in every base-corpus query, causing cross-contamination.
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, sparse_vector FROM chunks WHERE session_id IS NOT DISTINCT FROM %s",
            (session_id,),
        )
        return {row[0]: row[1] for row in cur.fetchall()}


def sparse_dot_product(query_sparse: dict, chunk_sparse: dict) -> float:
    score = 0.0
    # iterate over the smaller dict for speed
    smaller, larger = (
        (query_sparse, chunk_sparse)
        if len(query_sparse) < len(chunk_sparse)
        else (chunk_sparse, query_sparse)
    )
    for token_id, weight in smaller.items():
        if token_id in larger:
            score += weight * larger[token_id]
    return score


def sparse_search(conn, query_sparse: dict, top_n=TOP_N_PER_MODE, session_id=None):
    """Returns list of (chunk_id, score) ordered by descending sparse score."""
    all_sparse = fetch_all_sparse_vectors(conn, session_id=session_id)
    scored = [
        (chunk_id, sparse_dot_product(query_sparse, chunk_sparse or {}))
        for chunk_id, chunk_sparse in all_sparse.items()
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]


def rrf_fuse(dense_results, sparse_results, rrf_k=RRF_K):
    """
    dense_results: [(chunk_id, distance), ...] ascending distance (best first)
    sparse_results: [(chunk_id, score), ...] descending score (best first)
    Returns: [(chunk_id, rrf_score), ...] descending rrf_score (best first)
    """
    rrf_scores = {}

    for rank, (chunk_id, _) in enumerate(dense_results, start=1):
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)

    for rank, (chunk_id, _) in enumerate(sparse_results, start=1):
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)

    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return fused


def fetch_chunk_details(conn, chunk_ids):
    """Fetch full chunk content for a list of already-scoped IDs.

    NOTE: This function does NOT apply session_id filtering — it trusts that
    chunk_ids were produced by dense_search() and fetch_all_sparse_vectors(),
    which are both session-scoped upstream. Do not call this independently
    with unscoped IDs and assume results are session-safe.
    """
    if not chunk_ids:
        return {}
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(
            """
            SELECT c.id, c.chunk_text, c.doc_title, c.filepath, c.heading,
                   c.category, d.external_id
            FROM chunks c
            LEFT JOIN documents d ON d.id = c.document_id
            WHERE c.id = ANY(%s)
            """,
            (chunk_ids,),
        )
        return {row["id"]: row for row in cur.fetchall()}


def hybrid_retrieve(query: str, top_k: int = 5, conn=None, session_id=None):
    """
    Full pipeline: embed query -> dense search -> sparse search -> RRF fuse
    -> return top_k results with chunk content and metadata.

    session_id=None (default): queries base corpus only (session_id IS NULL).
    session_id=<uuid>:         queries that session's chunks exclusively.
    Mixed-corpus retrieval (base + session) is intentionally not supported —
    see DECISIONS.md [P6 Retrieval] for rationale.

    All existing call sites pass query positionally and other params as keywords,
    so adding session_id as the last keyword param is backward-compatible.
    """
    own_conn = conn is None
    if own_conn:
        conn = get_connection()

    try:
        _t0 = time.perf_counter()
        dense_vec, sparse_vec = embed_query(query)
        print(f"[TIMING] embed_query: {time.perf_counter() - _t0:.3f}s")

        _t0 = time.perf_counter()
        dense_results = dense_search(conn, dense_vec, session_id=session_id)
        print(f"[TIMING] dense_search: {time.perf_counter() - _t0:.3f}s  ({len(dense_results)} results)")

        _t0 = time.perf_counter()
        # fetch_all_sparse_vectors does the DB round-trip; scoring is separate
        all_sparse = {}
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, sparse_vector FROM chunks WHERE session_id IS NOT DISTINCT FROM %s",
                (session_id,),
            )
            all_sparse = {row[0]: row[1] for row in cur.fetchall()}
        print(f"[TIMING] sparse_fetch_db: {time.perf_counter() - _t0:.3f}s  ({len(all_sparse)} chunk vectors fetched)")

        _t0 = time.perf_counter()
        scored = [
            (chunk_id, sparse_dot_product(sparse_vec, chunk_sparse or {}))
            for chunk_id, chunk_sparse in all_sparse.items()
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        sparse_results = scored[:TOP_N_PER_MODE]
        print(f"[TIMING] sparse_score_python: {time.perf_counter() - _t0:.3f}s  ({len(all_sparse)} dot-products)")

        _t0 = time.perf_counter()
        fused = rrf_fuse(dense_results, sparse_results)
        print(f"[TIMING] rrf_fuse: {time.perf_counter() - _t0:.4f}s")

        top_ids = [chunk_id for chunk_id, _ in fused[:top_k]]

        _t0 = time.perf_counter()
        details = fetch_chunk_details(conn, top_ids)
        print(f"[TIMING] fetch_chunk_details: {time.perf_counter() - _t0:.3f}s  ({len(details)} rows)")

        results = []
        for chunk_id, rrf_score in fused[:top_k]:
            detail = details.get(chunk_id)
            if detail is None:
                continue
            results.append(
                {
                    "chunk_id":   chunk_id,
                    "rrf_score":  rrf_score,
                    "chunk_text": detail["chunk_text"],
                    "doc_title":  detail["doc_title"],
                    "filepath":   detail["filepath"],
                    "heading":    detail["heading"],
                    "category":   detail["category"],
                    "external_id": detail.get("external_id"),  # None for non-document chunks
                }
            )
        return results
    finally:
        if own_conn:
            conn.close()


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "How do I add a path parameter in FastAPI?"
    print(f"Query: {query}\n")
    results = hybrid_retrieve(query, top_k=5)
    for i, r in enumerate(results, start=1):
        print(f"--- Result {i} (rrf_score={r['rrf_score']:.5f}) ---")
        print(f"Doc: {r['doc_title']}  |  Heading: {r['heading']}")
        print(f"Path: {r['filepath']}")
        print(r["chunk_text"][:300].replace("\n", " ") + "...")
        print()
