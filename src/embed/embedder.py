"""
Phase 2: BGE-M3 embedding pipeline.

Reads chunks that don't yet have a dense_vector, computes dense + sparse
embeddings via BGE-M3 (CPU-only), writes both back to the chunks table.

Sparse vectors are stored as jsonb ({token_id: weight}) rather than going
through a Postgres full-text/BM25 extension — BGE-M3's sparse output is a
learned lexical-weight vector over its own vocabulary, not classic BM25, so
scoring it in Python keeps dense and sparse fusion logic in one place
(needed for RRF in the next step) and avoids installing a custom Postgres
extension for a corpus this size.

Run from repo root: python -m src.embed.embedder
"""
import os
import time

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv
from FlagEmbedding import BGEM3FlagModel

load_dotenv()

import torch
torch.set_num_threads(8)

DB_DSN = os.environ.get(
    "DATABASE_URL", "postgresql://rag:devpass@localhost:5433/rag_capstone"
)

# Optimized batch size for 8-core CPU
BATCH_SIZE = 32
MAX_LENGTH = 512


def get_connection():
    return psycopg2.connect(DB_DSN)


def fetch_unembedded_chunks(conn):
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(
            """
            SELECT id, chunk_text
            FROM chunks
            WHERE dense_vector IS NULL
            ORDER BY id
            """
        )
        return cur.fetchall()


def sparse_to_jsonable(lexical_weights: dict) -> dict:
    """FlagEmbedding returns {token_id: np.float32 weight}; cast to
    JSON-safe {str: float} for the jsonb column."""
    return {str(k): float(v) for k, v in lexical_weights.items()}


def embed_and_store(conn, model, rows):
    total = len(rows)
    print(f"Embedding {total} chunks in batches of {BATCH_SIZE}...")

    for start in range(0, total, BATCH_SIZE):
        batch = rows[start : start + BATCH_SIZE]
        texts = [r["chunk_text"] for r in batch]

        t0 = time.time()
        output = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            max_length=MAX_LENGTH,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,  # not using ColBERT-style late interaction
        )
        dense_vecs = output["dense_vecs"]
        sparse_vecs = output["lexical_weights"]

        with conn.cursor() as cur:
            for row, dense, sparse in zip(batch, dense_vecs, sparse_vecs):
                dense_list = dense.tolist()
                sparse_json = sparse_to_jsonable(sparse)
                cur.execute(
                    """
                    UPDATE chunks
                    SET dense_vector = %s::vector,
                        sparse_vector = %s::jsonb
                    WHERE id = %s
                    """,
                    (dense_list, psycopg2.extras.Json(sparse_json), row["id"]),
                )
        conn.commit()

        elapsed = time.time() - t0
        done = start + len(batch)
        print(f"  {done}/{total} chunks embedded ({elapsed:.1f}s for this batch)")


def main():
    print("Loading BGE-M3 (first run downloads ~2.2GB, may take a while)...")
    # use_fp16=False: fp16 gives no speed benefit on CPU and BGE-M3's
    # CPU path doesn't reliably support it anyway.
    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)

    conn = get_connection()
    try:
        rows = fetch_unembedded_chunks(conn)
        if not rows:
            print("No unembedded chunks found. Nothing to do.")
            return
        embed_and_store(conn, model, rows)
        print("Done.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
