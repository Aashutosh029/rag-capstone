"""
ingest_scifact.py  --  SciFact corpus ingestion pipeline (resumable rounds)

Supports processing the full corpus.jsonl in resumable rounds of ~1,000 documents:
  1. Counts remaining documents from corpus.jsonl not yet in DB (via external_id).
  2. Processes documents in insertion order, skipping already-present docs near-instantly.
  3. Executes per-batch checkpoints (insert + chunk + commit + embed + commit).
     Any interrupt mid-round leaves the database in a fully valid, queryable state.
  4. Stops cleanly after ~1,000 NEW documents have been inserted and embedded.
  5. Prints a round summary: docs processed, total in DB, total remaining, rounds left.
  6. Re-running immediately picks up where the last round left off without manual bookkeeping.

Usage:
  python -m scripts.ingest_scifact --dry-run
  python -m scripts.ingest_scifact                    # Default: 1 round (~1,000 new docs)
  python -m scripts.ingest_scifact --round-size 1000  # Explicit round size
  python -m scripts.ingest_scifact --round-size 0     # Ingest ALL remaining docs
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

from src.chunk.splitter import chunk_document

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT     = Path(__file__).resolve().parents[1]
RAW_DIR       = REPO_ROOT / "data" / "raw"  / "scifact"
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "scifact"
CORPUS_FILE   = RAW_DIR / "corpus.jsonl"
QUERIES_FILE  = RAW_DIR / "queries.jsonl"
QRELS_FILE    = RAW_DIR / "qrels" / "test.tsv"
MIGRATION_SQL = REPO_ROOT / "scripts" / "migrate_add_external_id.sql"
OUT_QUERIES   = PROCESSED_DIR / "test_queries.jsonl"

# ---------------------------------------------------------------------------
# Ingestion settings
# ---------------------------------------------------------------------------
BATCH_SIZE         = 64    # documents per insert+embed checkpoint
CATEGORY           = "scifact"
EMBED_BATCH        = 32    # chunks per BGE-M3 encode() call
DEFAULT_ROUND_SIZE = 1000  # target new documents per round


# ============================================================
# DB helpers
# ============================================================

def get_conn() -> psycopg2.extensions.connection:
    load_dotenv()
    dsn = os.getenv("DATABASE_URL", "postgresql://rag:devpass@localhost:5432/rag_capstone")
    conn = psycopg2.connect(dsn)
    conn.autocommit = False
    return conn


def apply_migration(conn) -> None:
    if MIGRATION_SQL.exists():
        sql = MIGRATION_SQL.read_text(encoding="utf-8")
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
        print("[migration] migrate_add_external_id.sql applied (idempotent).")


def get_existing_external_ids(conn) -> set[str]:
    """Return set of all external_id strings currently present in documents table."""
    with conn.cursor() as cur:
        cur.execute("SELECT external_id FROM documents WHERE external_id IS NOT NULL;")
        return {str(r[0]) for r in cur.fetchall()}


def scan_corpus_counts(corpus_file: Path, existing_ids: set[str]) -> tuple[int, int]:
    """
    Count total documents in corpus.jsonl and how many are NOT yet in DB.
    Returns (total_corpus_docs, remaining_docs).
    """
    total = 0
    remaining = 0
    with corpus_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            total += 1
            doc = json.loads(line)
            cid = str(doc["_id"])
            if cid not in existing_ids:
                remaining += 1
    return total, remaining


def insert_document(cur, *, filepath: str, doc_title: str,
                    category: str, raw_content: str,
                    external_id: str) -> int | None:
    """
    Insert one document row. Returns the new internal id, or None if
    the filepath already exists (ON CONFLICT DO NOTHING -> skip).
    """
    cur.execute(
        """
        INSERT INTO documents (filepath, doc_title, category, raw_content, external_id)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (filepath) DO NOTHING
        RETURNING id;
        """,
        (filepath, doc_title, category, raw_content, external_id),
    )
    row = cur.fetchone()
    return row[0] if row else None


def insert_chunks(cur, chunks, document_id: int) -> None:
    for chunk in chunks:
        cur.execute(
            """
            INSERT INTO chunks
                (document_id, heading, chunk_text, parent_text,
                 chunk_index, filepath, category, doc_title, token_count)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
            """,
            (
                document_id,
                chunk.heading,
                chunk.chunk_text,
                chunk.parent_text,
                chunk.chunk_index,
                chunk.filepath,
                chunk.category,
                chunk.doc_title,
                chunk.token_count,
            ),
        )


def fetch_unembedded_for_docs(conn, doc_ids: list[int]) -> list[dict]:
    """Return all chunk rows that belong to these doc IDs and lack embeddings."""
    if not doc_ids:
        return []
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(
            """
            SELECT id, chunk_text
            FROM chunks
            WHERE document_id = ANY(%s)
              AND dense_vector IS NULL
            ORDER BY id;
            """,
            (doc_ids,),
        )
        return cur.fetchall()


# ============================================================
# Embedding helpers
# ============================================================

def embed_chunks(conn, model, rows: list[dict], embed_batch: int = EMBED_BATCH) -> None:
    """Embed a list of {id, chunk_text} rows and write back to DB in embed_batch increments."""
    total = len(rows)
    for start in range(0, total, embed_batch):
        t0 = time.time()
        batch = rows[start : start + embed_batch]
        texts = [r["chunk_text"] for r in batch]

        output = model.encode(
            texts,
            batch_size=embed_batch,
            max_length=512,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense_vecs  = output["dense_vecs"]
        sparse_vecs = output["lexical_weights"]

        with conn.cursor() as cur:
            for row, dense, sparse in zip(batch, dense_vecs, sparse_vecs):
                dense_list  = dense.tolist()
                sparse_json = {str(k): float(v) for k, v in sparse.items()}
                cur.execute(
                    """
                    UPDATE chunks
                    SET dense_vector  = %s::vector,
                        sparse_vector = %s::jsonb
                    WHERE id = %s;
                    """,
                    (dense_list, psycopg2.extras.Json(sparse_json), row["id"]),
                )
        conn.commit()

        elapsed = time.time() - t0
        done = start + len(batch)
        cps = len(batch) / elapsed if elapsed > 0 else 0
        print(f"      Chunks [{done:>3}/{total}] embedded ({elapsed:.1f}s, {cps:.2f} chk/s)", flush=True)


def check_and_embed_pending_chunks(conn, model, embed_batch: int = EMBED_BATCH) -> int:
    """Ensure any existing chunks in DB lacking dense_vector are embedded first."""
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
    if rows:
        print(f"\n[recovery] Found {len(rows)} unembedded chunks in DB. Embedding them first ...", flush=True)
        embed_chunks(conn, model, rows, embed_batch=embed_batch)
        print(f"[recovery] Successfully embedded {len(rows)} pending chunks.\n", flush=True)
    return len(rows)


# ============================================================
# Step 1 — filter test queries
# ============================================================

def load_test_query_ids() -> set[str]:
    ids: set[str] = set()
    with QRELS_FILE.open(encoding="utf-8") as fh:
        next(fh)   # skip header row
        for line in fh:
            parts = line.strip().split("\t")
            if parts:
                ids.add(parts[0])
    return ids


def write_test_queries(test_ids: set[str]) -> int:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    written = 0
    with QUERIES_FILE.open(encoding="utf-8") as src, \
         OUT_QUERIES.open("w", encoding="utf-8") as dst:
        for line in src:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record["_id"] in test_ids:
                dst.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
    return written


# ============================================================
# Step 2+3 — corpus ingestion with per-batch checkpoint & round limit
# ============================================================

def ingest_corpus(
    conn,
    model,
    existing_ids: set[str],
    round_size: int = DEFAULT_ROUND_SIZE,
    batch_size: int = BATCH_SIZE,
    embed_batch: int = EMBED_BATCH,
    dry_run: bool = False,
) -> tuple[int, int]:
    """
    Returns (docs_inserted_this_round, chunks_created_this_round).
    Streams corpus.jsonl in insertion order, skipping already-present docs.
    Processes batch_size new documents at a time; embeds immediately after
    each batch so the corpus is always in a consistent state.
    Stops cleanly when docs_inserted_this_round >= round_size (if round_size > 0).
    """
    docs_inserted_this_round = 0
    chunks_created_this_round = 0
    batch_docs: list[dict] = []
    batch_idx = 0

    def _flush(batch: list[dict], b_idx: int) -> tuple[int, int]:
        docs_inserted = 0
        new_doc_ids: list[int] = []
        batch_chunks_count = 0

        with conn.cursor() as cur:
            for rec in batch:
                corpus_id = str(rec["_id"])
                title = rec.get("title", "").strip()
                text  = rec.get("text", "").strip()
                filepath = f"scifact::{corpus_id}"

                md_text = f"# {title}\n\n{text}" if title else text

                chunks = chunk_document(
                    md_text,
                    filepath=filepath,
                    category=CATEGORY,
                    doc_title=title,
                )

                if dry_run:
                    docs_inserted += 1
                    batch_chunks_count += len(chunks)
                    continue

                doc_id = insert_document(
                    cur,
                    filepath=filepath,
                    doc_title=title,
                    category=CATEGORY,
                    raw_content=md_text,
                    external_id=corpus_id,
                )
                if doc_id is None:
                    continue

                insert_chunks(cur, chunks, doc_id)
                new_doc_ids.append(doc_id)
                docs_inserted += 1
                batch_chunks_count += len(chunks)

        if not dry_run and new_doc_ids:
            conn.commit()  # commit documents + chunks before embedding
            chunk_rows = fetch_unembedded_for_docs(conn, new_doc_ids)
            if chunk_rows:
                embed_chunks(conn, model, chunk_rows, embed_batch=embed_batch)

        return docs_inserted, batch_chunks_count

    print(f"\nStreaming corpus from {CORPUS_FILE.name} in insertion order ...", flush=True)

    with CORPUS_FILE.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cid = str(rec["_id"])

            # Near-instant skip for documents already in DB
            if cid in existing_ids:
                continue

            batch_docs.append(rec)

            if len(batch_docs) >= batch_size:
                batch_idx += 1
                t_b0 = time.time()
                print(f"\n[Batch {batch_idx:>2}] Ingesting {len(batch_docs)} new docs ...", flush=True)
                ins, chks = _flush(batch_docs, batch_idx)
                for d in batch_docs:
                    existing_ids.add(str(d["_id"]))
                docs_inserted_this_round += ins
                chunks_created_this_round += chks
                b_elapsed = time.time() - t_b0
                b_rate = ins / b_elapsed if b_elapsed > 0 else 0
                print(
                    f"[Batch {batch_idx:>2} Done] {ins} docs ({chks} chunks) in {b_elapsed:.1f}s ({b_rate:.2f} docs/s) | "
                    f"Round progress: {docs_inserted_this_round} docs",
                    flush=True,
                )
                batch_docs = []

                if round_size > 0 and docs_inserted_this_round >= round_size:
                    print(
                        f"\n[Round Complete] Target round size reached ({docs_inserted_this_round} >= {round_size} new docs). Stopping cleanly.",
                        flush=True,
                    )
                    break

    # Final partial batch
    if batch_docs and (round_size <= 0 or docs_inserted_this_round < round_size):
        batch_idx += 1
        t_b0 = time.time()
        print(f"\n[Final Batch {batch_idx:>2}] Ingesting remaining {len(batch_docs)} new docs ...", flush=True)
        ins, chks = _flush(batch_docs, batch_idx)
        for d in batch_docs:
            existing_ids.add(str(d["_id"]))
        docs_inserted_this_round += ins
        chunks_created_this_round += chks
        b_elapsed = time.time() - t_b0
        print(
            f"[Final Batch Done] {ins} docs ({chks} chunks) in {b_elapsed:.1f}s | "
            f"Round progress: {docs_inserted_this_round} docs",
            flush=True,
        )
        batch_docs = []

    return docs_inserted_this_round, chunks_created_this_round


# ============================================================
# Step 4 — Round summary report
# ============================================================

def print_round_summary(
    conn,
    docs_this_round: int,
    chunks_this_round: int,
    total_corpus_docs: int,
    elapsed_seconds: float,
    round_size: int = DEFAULT_ROUND_SIZE,
    dry_run: bool = False,
) -> None:
    print()
    print("=" * 70)
    print("  ROUND SUMMARY & STATUS" if not dry_run else "  DRY-RUN ROUND SUMMARY")
    print("=" * 70)
    print(f"  New documents processed this round : {docs_this_round}")
    print(f"  New chunks created & embedded      : {chunks_this_round}")
    print(f"  Round elapsed time                 : {elapsed_seconds / 60:.2f} min ({elapsed_seconds:.1f}s)")
    if elapsed_seconds > 0:
        rate = docs_this_round / elapsed_seconds
        chunk_rate = chunks_this_round / elapsed_seconds
        print(f"  Processing throughput              : {rate:.2f} docs/s | {chunk_rate:.2f} chunks/s")
    print("-" * 70)

    if not dry_run:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents;")
            total_docs_in_db = cur.fetchone()[0]

            cur.execute("SELECT COUNT(*) FROM chunks;")
            total_chunks_in_db = cur.fetchone()[0]

            cur.execute("SELECT COUNT(*) FROM chunks WHERE dense_vector IS NOT NULL;")
            embedded_chunks = cur.fetchone()[0]

            cur.execute("SELECT COUNT(*) FROM chunks WHERE dense_vector IS NULL;")
            unembedded_chunks = cur.fetchone()[0]

            cur.execute(
                "SELECT id, external_id, doc_title FROM documents "
                "WHERE external_id IS NOT NULL ORDER BY id DESC LIMIT 3;"
            )
            sample_rows = cur.fetchall()

        total_remaining = max(0, total_corpus_docs - total_docs_in_db)
        print(f"  Total documents now in DB          : {total_docs_in_db} / {total_corpus_docs}")
        print(f"  Total chunks now in DB             : {total_chunks_in_db}")
        print(f"  Embedded chunks in DB              : {embedded_chunks}")
        print(f"  Unembedded chunks in DB            : {unembedded_chunks}")
        print(f"  Total corpus docs remaining        : {total_remaining}")

        eff_size = docs_this_round if docs_this_round > 0 else (round_size if round_size > 0 else 1000)
        rounds_left = math.ceil(total_remaining / eff_size) if total_remaining > 0 else 0
        if total_remaining > 0:
            print(f"  Estimated rounds left (~{eff_size} docs/round) : ~{rounds_left} round(s)")
        else:
            print(f"  Estimated rounds left              : 0 (Corpus fully ingested!)")

        print("-" * 70)
        print("  Sample latest external_id mappings (3 rows):")
        for row in sample_rows:
            print(f"    internal id={row[0]}  external_id={row[1]}  title={row[2][:50]!r}")
    else:
        print(f"  [dry-run] No database modifications made.")

    print("=" * 70)


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest SciFact corpus into the RAG database in resumable rounds."
    )
    parser.add_argument(
        "--round-size",
        type=int,
        default=DEFAULT_ROUND_SIZE,
        help=f"Number of new documents to ingest in this round (default: {DEFAULT_ROUND_SIZE}). Set to 0 to ingest all remaining.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Documents per insert+embed checkpoint (default: {BATCH_SIZE}).",
    )
    parser.add_argument(
        "--embed-batch",
        type=int,
        default=EMBED_BATCH,
        help=f"Chunks per BGE-M3 encode() call (default: {EMBED_BATCH}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and count without writing to the DB or embedding.",
    )
    args = parser.parse_args()

    if not CORPUS_FILE.exists():
        print(f"[ERROR] {CORPUS_FILE} not found. Run scripts/download_scifact.py first.", file=sys.stderr)
        sys.exit(1)

    conn = get_conn()

    # Step 0 — apply migration (idempotent)
    if not args.dry_run:
        apply_migration(conn)
    else:
        print("[dry-run] Skipping migration.")

    # Step 1 — check test queries
    print("\n[Step 1] Checking test queries ...")
    test_ids = load_test_query_ids()
    print(f"  Distinct test query-ids in qrels/test.tsv : {len(test_ids)}")
    if not args.dry_run:
        if not OUT_QUERIES.exists():
            n_written = write_test_queries(test_ids)
            print(f"  Written to {OUT_QUERIES.relative_to(REPO_ROOT)} : {n_written} queries")
        else:
            print(f"  {OUT_QUERIES.relative_to(REPO_ROOT)} already exists.")
    else:
        print("[dry-run] Skipping test_queries.jsonl check.")

    # Step 2 (Requirement 1) — count remaining docs before starting
    print("\n[Step 2] Scanning corpus and database counts ...")
    existing_ids = get_existing_external_ids(conn)
    total_corpus_docs, remaining_docs = scan_corpus_counts(CORPUS_FILE, existing_ids)
    print("=" * 70)
    print(f"  Total docs in corpus.jsonl       : {total_corpus_docs:,}")
    print(f"  Docs already in database         : {len(existing_ids):,}")
    print(f"  Docs remaining to ingest         : {remaining_docs:,}")
    print(f"  Target new docs this round       : ~{args.round_size if args.round_size > 0 else remaining_docs:,}")
    print("=" * 70)

    if remaining_docs == 0:
        print("\nAll corpus documents are already ingested in the database! Zero remaining.")
        conn.close()
        return

    # Step 3 — Load model if needed
    t_round_start = time.time()
    if args.dry_run:
        model = None
    else:
        print("\n[Step 3] Loading BGE-M3 model (CPU, 8 threads, use_fp16=False) ...", flush=True)
        import torch
        torch.set_num_threads(8)
        from FlagEmbedding import BGEM3FlagModel
        t_m0 = time.time()
        model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)
        print(f"Model loaded in {time.time() - t_m0:.1f}s\n", flush=True)

        # Recovery check: embed any chunks that may have been left unembedded
        check_and_embed_pending_chunks(conn, model, embed_batch=args.embed_batch)

    # Step 4 — Run the ingestion round
    docs_inserted, chunks_created = ingest_corpus(
        conn,
        model,
        existing_ids=existing_ids,
        round_size=args.round_size,
        batch_size=args.batch_size,
        embed_batch=args.embed_batch,
        dry_run=args.dry_run,
    )

    # Step 5 — Report round summary
    elapsed = time.time() - t_round_start
    print_round_summary(
        conn,
        docs_this_round=docs_inserted,
        chunks_this_round=chunks_created,
        total_corpus_docs=total_corpus_docs,
        elapsed_seconds=elapsed,
        round_size=args.round_size,
        dry_run=args.dry_run,
    )

    conn.close()
    print("\nRound execution finished.")


if __name__ == "__main__":
    main()
