# -*- coding: utf-8 -*-
"""
purge_corpus.py -- Wipe all ingested corpus data from the RAG database.

What this script does
─────────────────────
1. Truncates `chunks` and `documents` (CASCADE handles FK order automatically).
2. Explicitly calls setval() on both SERIAL sequences to reset them to 1,
   guarding against the desync issues we've seen after partial deletes.
3. Verifies row counts are 0 and sequences are back at 1.

What this script does NOT touch
────────────────────────────────
• Schema, indexes, or extensions
• `users` / `chat_history` tables
• splitter.py, chunk_document, or anything in the retrieval pipeline
• The .env file or any code files

Usage
─────
    # from the repo root
    python -m scripts.purge_corpus

    # or with an explicit DB URL
    DATABASE_URL=postgresql://rag:devpass@localhost:5432/rag_capstone \\
        python -m scripts.purge_corpus

    # dry-run (prints the SQL but does not commit)
    python -m scripts.purge_corpus --dry-run
"""

import argparse
import os
import sys

import psycopg2
from dotenv import load_dotenv

# ──────────────────────────────────────────────────────────────────────────────
# Tables and their SERIAL sequences targeted for purge.
# Order matters for the TRUNCATE statement (children first so FK constraints
# are respected even without CASCADE), though we use RESTART IDENTITY CASCADE
# anyway to be safe.
# ──────────────────────────────────────────────────────────────────────────────
CORPUS_TABLES = ["chunks", "documents"]

SEQUENCES = {
    "documents": "documents_id_seq",
    "chunks": "chunks_id_seq",
}

RESET_SEQ_VALUE = 1   # setval is 1-based; next INSERT will use 1


def _banner(msg: str) -> None:
    print(f"\n{'-' * 60}")
    print(f"  {msg}")
    print(f"{'-' * 60}")


def _row_counts(cur) -> dict[str, int]:
    counts = {}
    for tbl in CORPUS_TABLES:
        cur.execute(f"SELECT COUNT(*) FROM {tbl};")
        counts[tbl] = cur.fetchone()[0]
    return counts


def _seq_values(cur) -> dict[str, int]:
    values = {}
    for tbl, seq in SEQUENCES.items():
        cur.execute(f"SELECT last_value FROM {seq};")
        values[seq] = cur.fetchone()[0]
    return values


def purge(conn, dry_run: bool = False) -> bool:
    """
    Execute the purge inside a single transaction.

    Returns True if verification passes (or if dry_run).
    """
    with conn.cursor() as cur:

        # ── 1. Snapshot counts BEFORE ────────────────────────────────────────
        _banner("BEFORE — row counts")
        before = _row_counts(cur)
        for tbl, cnt in before.items():
            print(f"  {tbl:<20} {cnt:>10} rows")

        if dry_run:
            print("\n[DRY-RUN] No changes committed.")
            return True

        # ── 2. TRUNCATE corpus tables ─────────────────────────────────────────
        # RESTART IDENTITY resets owned sequences automatically, but we also
        # call setval() explicitly in step 3 to be bulletproof (especially when
        # sequences aren't "owned" due to migrations or manual schema edits).
        # CASCADE drops dependent FK rows automatically (chunks → documents).
        _banner("Truncating corpus tables")
        truncate_sql = (
            "TRUNCATE TABLE "
            + ", ".join(CORPUS_TABLES)
            + " RESTART IDENTITY CASCADE;"
        )
        print(f"  SQL: {truncate_sql}")
        cur.execute(truncate_sql)
        print("  ✓ TRUNCATE executed")

        # ── 3. Explicit setval() — guards against sequence desync ─────────────
        _banner("Resetting SERIAL sequences via setval()")
        for tbl, seq in SEQUENCES.items():
            # setval(seq, value, is_called=False) means the NEXT nextval()
            # call will return exactly RESET_SEQ_VALUE (i.e. 1).
            cur.execute(
                "SELECT setval(%s, %s, false);",
                (seq, RESET_SEQ_VALUE),
            )
            result = cur.fetchone()[0]
            print(f"  {seq:<35} → setval result: {result}")

        # ── 4. Commit ─────────────────────────────────────────────────────────
        conn.commit()
        print("\n  ✓ Transaction committed")

        # ── 5. Verify row counts AFTER ────────────────────────────────────────
        _banner("AFTER — row counts (should all be 0)")
        after = _row_counts(cur)
        count_ok = True
        for tbl, cnt in after.items():
            status = "✓" if cnt == 0 else "✗ FAIL"
            print(f"  {tbl:<20} {cnt:>10} rows   {status}")
            if cnt != 0:
                count_ok = False

        # ── 6. Verify sequence values AFTER ───────────────────────────────────
        _banner("AFTER — sequence last_value (should all be 1)")
        seq_values = _seq_values(cur)
        seq_ok = True
        for seq, val in seq_values.items():
            # With is_called=False, last_value stored is our RESET_SEQ_VALUE.
            status = "✓" if val == RESET_SEQ_VALUE else "✗ FAIL"
            print(f"  {seq:<35} last_value={val}   {status}")
            if val != RESET_SEQ_VALUE:
                seq_ok = False

        # ── 7. Summary ────────────────────────────────────────────────────────
        _banner("Summary")
        all_ok = count_ok and seq_ok
        if all_ok:
            print("  ✅ Corpus purge complete. Schema, indexes, and non-corpus")
            print("     tables (users, chat_history) are untouched.")
        else:
            print("  ❌ Verification failed — check output above.")

        return all_ok


def main() -> None:
    # Ensure stdout can handle UTF-8 check-marks on Windows terminals.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Purge all ingested corpus data (documents + chunks) from the RAG database.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print row counts and planned SQL without committing any changes.",
    )
    args = parser.parse_args()

    load_dotenv()

    db_url = os.getenv(
        "DATABASE_URL",
        "postgresql://rag:devpass@localhost:5432/rag_capstone",
    )

    print(f"Connecting to: {db_url.split('@')[-1]}")  # hide credentials in output

    try:
        conn = psycopg2.connect(db_url)
        conn.autocommit = False
    except psycopg2.OperationalError as exc:
        print(f"\n[ERROR] Could not connect to database:\n  {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        success = purge(conn, dry_run=args.dry_run)
    except Exception as exc:
        conn.rollback()
        print(f"\n[ERROR] Unexpected error — transaction rolled back:\n  {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        conn.close()

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
