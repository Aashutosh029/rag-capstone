"""
inspect_scifact.py — Schema inspection for data/raw/scifact/

Reads directly from the raw files without modifying them.
Prints:
  - Field names for corpus.jsonl and queries.jsonl
  - One full sample record from each
  - First 5 rows of qrels/test.tsv
  - Total counts vs BEIR's published figures
  - A clear PASS / FAIL flag if counts diverge

Usage:
    python -m scripts.inspect_scifact
"""

import csv
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR   = REPO_ROOT / "data" / "raw" / "scifact"
CORPUS    = RAW_DIR / "corpus.jsonl"
QUERIES   = RAW_DIR / "queries.jsonl"
QRELS     = RAW_DIR / "qrels" / "test.tsv"

# ---------------------------------------------------------------------------
# BEIR published reference stats for SciFact
#   Source: Thakur et al. (2021) BEIR paper, Table 1
#           https://huggingface.co/datasets/BeIR/scifact
#
# NOTE: The BEIR zip ships queries.jsonl with ALL 1,109 SciFact claims
# (train + dev + test splits combined).  The BEIR-benchmark test set
# consists of the 300 claims whose query-ids appear in qrels/test.tsv.
# We report both numbers and validate the test-split count via qrels.
# ---------------------------------------------------------------------------
EXPECTED_CORPUS_COUNT       = 5_183
EXPECTED_QUERIES_ALL        = 1_109   # all splits in queries.jsonl
EXPECTED_QUERIES_TEST_SPLIT =   300   # distinct query-ids in qrels/test.tsv
# qrels rows: annotator coverage ~1–2 relevant docs per query
EXPECTED_QRELS_MIN          =   300
EXPECTED_QRELS_MAX          = 1_500

SEP = "=" * 65


def _check_file(path: Path, label: str) -> None:
    if not path.exists():
        print(f"[ERROR] {label} not found: {path}", file=sys.stderr)
        sys.exit(1)


def _read_jsonl_first(path: Path) -> tuple[dict, int]:
    """Return (first_record, total_count)."""
    first = None
    count = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if first is None:
                first = record
            count += 1
    return first, count


def _read_tsv(path: Path, preview_rows: int = 5) -> tuple[list[str], list[list[str]], int, int]:
    """Return (header, preview_rows_list, total_data_rows, distinct_query_ids)."""
    header = []
    preview = []
    total = 0
    query_ids: set[str] = set()
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for i, row in enumerate(reader):
            if i == 0:
                header = row
            else:
                total += 1
                if row:
                    query_ids.add(row[0])
                if len(preview) < preview_rows:
                    preview.append(row)
    return header, preview, total, len(query_ids)


def _flag(condition: bool) -> str:
    return "PASS" if condition else "FAIL !!!"


def main() -> None:
    for path, label in [
        (CORPUS,  "corpus.jsonl"),
        (QUERIES, "queries.jsonl"),
        (QRELS,   "qrels/test.tsv"),
    ]:
        _check_file(path, label)

    # ── corpus.jsonl ─────────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  corpus.jsonl")
    print(SEP)
    corpus_sample, corpus_count = _read_jsonl_first(CORPUS)

    print(f"\n  Field names : {list(corpus_sample.keys())}")
    print(f"\n  Sample record:")
    for k, v in corpus_sample.items():
        # Truncate long values for readability
        display = str(v)
        if len(display) > 200:
            display = display[:200] + "..."
        print(f"    {k!r}: {display!r}")

    # ── queries.jsonl ─────────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  queries.jsonl")
    print(SEP)
    query_sample, query_count = _read_jsonl_first(QUERIES)

    print(f"\n  Field names : {list(query_sample.keys())}")
    print(f"\n  Sample record:")
    for k, v in query_sample.items():
        print(f"    {k!r}: {v!r}")

    # ── qrels/test.tsv ────────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  qrels/test.tsv")
    print(SEP)
    qrels_header, qrels_preview, qrels_count, qrels_distinct_queries = _read_tsv(QRELS)

    print(f"\n  Columns             : {qrels_header}")
    print(f"  Total rows          : {qrels_count}")
    print(f"  Distinct query-ids  : {qrels_distinct_queries}  (= test-split query count)")
    print(f"\n  First 5 data rows:")
    col_w = [max(len(h), 12) for h in qrels_header]
    header_row = "  " + "  ".join(h.ljust(col_w[i]) for i, h in enumerate(qrels_header))
    print(header_row)
    print("  " + "-" * (sum(col_w) + 2 * len(col_w)))
    for row in qrels_preview:
        print("  " + "  ".join(str(v).ljust(col_w[i]) for i, v in enumerate(row)))

    # ── Count verification vs published BEIR stats ────────────────────────────
    print(f"\n{SEP}")
    print("  COUNT VERIFICATION vs BEIR published figures")
    print(SEP)
    print()
    print("  NOTE: queries.jsonl ships ALL SciFact splits (train+dev+test).")
    print("        The test split is the 300 distinct query-ids in qrels/test.tsv.")
    print()

    corpus_ok      = corpus_count          == EXPECTED_CORPUS_COUNT
    queries_all_ok = query_count           == EXPECTED_QUERIES_ALL
    test_split_ok  = qrels_distinct_queries == EXPECTED_QUERIES_TEST_SPLIT
    qrels_ok       = EXPECTED_QRELS_MIN <= qrels_count <= EXPECTED_QRELS_MAX

    rows = [
        ("corpus.jsonl  (all docs)",        corpus_count,           EXPECTED_CORPUS_COUNT,
         corpus_ok),
        ("queries.jsonl (all splits)",       query_count,            EXPECTED_QUERIES_ALL,
         queries_all_ok),
        ("qrels/test.tsv distinct q-ids",    qrels_distinct_queries,  EXPECTED_QUERIES_TEST_SPLIT,
         test_split_ok),
        ("qrels/test.tsv total rows",        qrels_count,
         f"{EXPECTED_QRELS_MIN}-{EXPECTED_QRELS_MAX}",               qrels_ok),
    ]

    print(f"  {'File / Metric':<36} {'Actual':>8}   {'Expected':>14}   Status")
    print(f"  {'-'*36}  {'-'*8}   {'-'*14}   ------")
    for label, actual, expected, ok in rows:
        flag = _flag(ok)
        print(f"  {label:<36} {str(actual):>8}   {str(expected):>14}   {flag}")

    all_ok = corpus_ok and queries_all_ok and test_split_ok and qrels_ok
    print(f"\n  Overall: {'PASS - all counts match BEIR published stats' if all_ok else 'FAIL - see flagged rows above'}")

    print(f"\n{SEP}\n")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
