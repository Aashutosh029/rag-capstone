"""
ingest_subsampled_scifact.py -- Subsampled SciFact Ingestion & Embedding

Executes Option B:
1. Embeds existing unembedded chunks in DB (26 chunks).
2. Identifies all 283 unique relevant corpus-ids from qrels/test.tsv.
   Finds the 254 missing relevant documents and inserts them.
3. Samples 234 distractor documents (seed 42) from non-relevant, uningested docs
   to bring total documents in DB to exactly 1,000.
4. Chunks and embeds all new documents with BGE-M3 (EMBED_BATCH=32).
5. Verifies 100% coverage of ground-truth relevant docs (zero missing).
6. Reports final counts: total docs, total chunks, embedded chunks, unembedded chunks.

Usage:
    python -m scripts.ingest_subsampled_scifact --dry-run
    python -m scripts.ingest_subsampled_scifact
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

import torch
torch.set_num_threads(8)

from FlagEmbedding import BGEM3FlagModel
from src.chunk.splitter import chunk_document

REPO_ROOT     = Path(__file__).resolve().parents[1]
RAW_DIR       = REPO_ROOT / "data" / "raw" / "scifact"
CORPUS_FILE   = RAW_DIR / "corpus.jsonl"
QRELS_FILE    = RAW_DIR / "qrels" / "test.tsv"

CATEGORY      = "scifact"
TARGET_DOCS   = 1000
EMBED_BATCH   = 32
MAX_LENGTH    = 512


def get_conn():
    load_dotenv()
    dsn = os.getenv("DATABASE_URL", "postgresql://rag:devpass@localhost:5432/rag_capstone")
    conn = psycopg2.connect(dsn)
    conn.autocommit = False
    return conn


def get_relevant_corpus_ids() -> set[str]:
    """Parse qrels/test.tsv and return all unique relevant corpus IDs."""
    corpus_ids = set()
    with QRELS_FILE.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx == 0:
                continue  # skip header
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                corpus_ids.add(parts[1].strip())
    return corpus_ids


def get_existing_doc_external_ids(conn) -> set[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT external_id FROM documents WHERE external_id IS NOT NULL;")
        return {r[0] for r in cur.fetchall()}


def embed_batch_and_update(conn, model, chunk_rows: list[dict]):
    """Embed chunk_rows in batches of EMBED_BATCH and write dense+sparse vectors to DB."""
    total = len(chunk_rows)
    print(f"Embedding {total} chunks in batches of {EMBED_BATCH} ...", flush=True)

    t_start = time.time()
    for start in range(0, total, EMBED_BATCH):
        batch = chunk_rows[start : start + EMBED_BATCH]
        texts = [r["chunk_text"] for r in batch]

        t0 = time.time()
        output = model.encode(
            texts,
            batch_size=EMBED_BATCH,
            max_length=MAX_LENGTH,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense_vecs = output["dense_vecs"]
        sparse_vecs = output["lexical_weights"]

        with conn.cursor() as cur:
            for row, dense, sparse in zip(batch, dense_vecs, sparse_vecs):
                dense_list = dense.tolist()
                sparse_json = {str(k): float(v) for k, v in sparse.items()}
                cur.execute(
                    """
                    UPDATE chunks
                    SET dense_vector = %s::vector,
                        sparse_vector = %s::jsonb
                    WHERE id = %s;
                    """,
                    (dense_list, psycopg2.extras.Json(sparse_json), row["id"]),
                )
        conn.commit()

        elapsed = time.time() - t0
        done = start + len(batch)
        cps = len(batch) / elapsed if elapsed > 0 else 0
        rem_chunks = total - done
        overall_cps = done / (time.time() - t_start)
        eta_sec = rem_chunks / overall_cps if overall_cps > 0 else 0
        print(f"  [{done:>4}/{total}] embedded ({elapsed:.1f}s, {cps:.2f} chk/s) | ETA: {eta_sec / 60:.1f} min", flush=True)


def embed_existing_unembedded(conn, model):
    """Step 1: Embed any chunks currently in DB lacking dense_vector."""
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(
            """
            SELECT id, chunk_text
            FROM chunks
            WHERE dense_vector IS NULL
            ORDER BY id;
            """
        )
        rows = cur.fetchall()

    if not rows:
        print("[Step 1] Zero unembedded chunks found in DB.", flush=True)
        return

    print(f"\n[Step 1] Found {len(rows)} existing unembedded chunks in DB. Embedding now ...", flush=True)
    embed_batch_and_update(conn, model, rows)
    print(f"[Step 1] Successfully embedded {len(rows)} existing chunks.\n", flush=True)


def insert_doc_and_chunks(cur, doc_rec: dict) -> list[dict]:
    """Insert one document and its chunks into PostgreSQL. Returns list of {id, chunk_text}."""
    corpus_id = str(doc_rec["_id"])
    title = doc_rec.get("title", "").strip()
    text = doc_rec.get("text", "").strip()
    filepath = f"scifact::{corpus_id}"
    md_text = f"# {title}\n\n{text}" if title else text

    chunks = chunk_document(
        md_text,
        filepath=filepath,
        category=CATEGORY,
        doc_title=title,
    )

    cur.execute(
        """
        INSERT INTO documents (filepath, doc_title, category, raw_content, external_id)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (filepath) DO NOTHING
        RETURNING id;
        """,
        (filepath, title, CATEGORY, md_text, corpus_id),
    )
    row = cur.fetchone()
    if not row:
        return []  # already exists

    doc_id = row[0]
    inserted_chunks = []
    for c in chunks:
        cur.execute(
            """
            INSERT INTO chunks
                (document_id, heading, chunk_text, parent_text,
                 chunk_index, filepath, category, doc_title, token_count)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id;
            """,
            (
                doc_id,
                c.heading,
                c.chunk_text,
                c.parent_text,
                c.chunk_index,
                c.filepath,
                c.category,
                c.doc_title,
                c.token_count,
            ),
        )
        chunk_id = cur.fetchone()[0]
        inserted_chunks.append({"id": chunk_id, "chunk_text": c.chunk_text})

    return inserted_chunks


def run(dry_run: bool = False):
    conn = get_conn()
    try:
        print("=" * 70, flush=True)
        print(f"SUBSAMPLED SCIFACT INGESTION (Target: {TARGET_DOCS} docs)", flush=True)
        print("=" * 70, flush=True)

        # Inspect current state
        existing_ext_ids = get_existing_doc_external_ids(conn)
        relevant_ids = get_relevant_corpus_ids()

        present_relevant = relevant_ids.intersection(existing_ext_ids)
        missing_relevant = relevant_ids - existing_ext_ids

        current_doc_count = len(existing_ext_ids)
        print(f"Current docs in DB:            {current_doc_count}", flush=True)
        print(f"Total relevant docs in qrels:  {len(relevant_ids)}", flush=True)
        print(f"Relevant docs already in DB:   {len(present_relevant)}", flush=True)
        print(f"Missing relevant docs:         {len(missing_relevant)}", flush=True)

        needed_distractors = TARGET_DOCS - (current_doc_count + len(missing_relevant))
        print(f"Distractor docs needed:        {needed_distractors}", flush=True)
        print(f"Target total docs in DB:       {TARGET_DOCS}", flush=True)
        print("-" * 70, flush=True)

        # Stream corpus.jsonl to find missing relevant and candidate distractors
        print(f"Reading corpus from {CORPUS_FILE.name} ...", flush=True)
        missing_rel_docs = []
        candidate_distractors = []

        with CORPUS_FILE.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                doc = json.loads(line)
                cid = str(doc["_id"])
                if cid in missing_relevant:
                    missing_rel_docs.append(doc)
                elif cid not in relevant_ids and cid not in existing_ext_ids:
                    candidate_distractors.append(doc)

        print(f"Found all {len(missing_rel_docs)} missing relevant docs from corpus.", flush=True)
        print(f"Found {len(candidate_distractors)} available distractor docs.", flush=True)

        # Sample distractors with deterministic seed
        random.seed(42)
        sampled_distractors = random.sample(candidate_distractors, needed_distractors)
        print(f"Sampled {len(sampled_distractors)} distractor docs (seed=42).", flush=True)

        docs_to_insert = missing_rel_docs + sampled_distractors
        print(f"Total documents to insert:     {len(docs_to_insert)} ({len(missing_rel_docs)} relevant + {len(sampled_distractors)} distractors)", flush=True)

        # Dry-run chunk counting
        dry_chunks = 0
        for d in docs_to_insert:
            title = d.get("title", "").strip()
            text = d.get("text", "").strip()
            md = f"# {title}\n\n{text}" if title else text
            ch = chunk_document(md, filepath=f"scifact::{d['_id']}", category=CATEGORY, doc_title=title)
            dry_chunks += len(ch)

        print(f"Total new chunks to create:    {dry_chunks}", flush=True)
        print("-" * 70, flush=True)

        if dry_run:
            print("[DRY-RUN] Exiting without database modifications.", flush=True)
            return

        # Model loading
        print("\nLoading BGE-M3 model (CPU, use_fp16=False) ...", flush=True)
        t_model = time.time()
        model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)
        print(f"Model loaded in {time.time() - t_model:.1f}s\n", flush=True)

        # Step 1: Embed existing unembedded chunks
        embed_existing_unembedded(conn, model)

        # Step 2 & 3: Insert new documents and chunks
        print(f"\n[Step 2 & 3] Inserting {len(docs_to_insert)} documents and chunks into DB ...", flush=True)
        all_new_chunk_rows = []
        with conn.cursor() as cur:
            for doc in docs_to_insert:
                c_rows = insert_doc_and_chunks(cur, doc)
                all_new_chunk_rows.extend(c_rows)
        conn.commit()
        print(f"Inserted {len(docs_to_insert)} documents ({len(all_new_chunk_rows)} chunks) into DB.", flush=True)

        # Embed all new chunks
        print(f"\n[Embedding New Chunks] Starting embedding for {len(all_new_chunk_rows)} chunks ...", flush=True)
        embed_batch_and_update(conn, model, all_new_chunk_rows)

        # Step 4: Verification of 100% ground-truth coverage
        print("\n" + "=" * 70, flush=True)
        print("[Step 4: VERIFICATION] Checking ground-truth coverage ...", flush=True)
        final_ext_ids = get_existing_doc_external_ids(conn)
        missing_after = relevant_ids - final_ext_ids
        print(f"Total relevant IDs in qrels:  {len(relevant_ids)}", flush=True)
        print(f"Relevant IDs present in DB:   {len(relevant_ids.intersection(final_ext_ids))}", flush=True)
        print(f"Relevant IDs missing from DB: {len(missing_after)}", flush=True)
        assert len(missing_after) == 0, f"Error! {len(missing_after)} relevant docs missing from DB: {missing_after}"
        print("--> PASS: 100% ground truth coverage verified! Zero missing.", flush=True)

        # Step 5: Final Report
        print("\n" + "=" * 70, flush=True)
        print("[Step 5: FINAL COUNTS REPORT]", flush=True)
        print("=" * 70, flush=True)
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents;")
            total_docs = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM chunks;")
            total_chunks = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM chunks WHERE dense_vector IS NOT NULL;")
            embedded_chunks = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM chunks WHERE dense_vector IS NULL;")
            unembedded_chunks = cur.fetchone()[0]

        print(f"Total documents in DB:       {total_docs} (Target: {TARGET_DOCS})", flush=True)
        print(f"Total chunks in DB:          {total_chunks}", flush=True)
        print(f"Total embedded chunks:       {embedded_chunks}", flush=True)
        print(f"Total unembedded chunks:     {unembedded_chunks}", flush=True)
        assert unembedded_chunks == 0, f"Error: {unembedded_chunks} chunks remain unembedded!"
        assert total_docs == TARGET_DOCS, f"Error: Expected {TARGET_DOCS} docs, found {total_docs}!"
        print("--> PASS: Exactly 1,000 documents and 0 unembedded chunks confirmed!", flush=True)
        print("=" * 70, flush=True)

    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Inspect counts without writing to DB")
    args = parser.parse_args()
    run(dry_run=args.dry_run)
