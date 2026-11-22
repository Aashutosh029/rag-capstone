"""
download_scifact.py — Download the BEIR SciFact dataset into data/raw/scifact/

Source: https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
        (official BEIR cellar mirror, identical to the HuggingFace BeIR/scifact files)

Output layout (exactly as BEIR distributes it — no renaming or reformatting):
    data/raw/scifact/
    ├── corpus.jsonl
    ├── queries.jsonl
    └── qrels/
        └── test.tsv

Usage:
    python -m scripts.download_scifact              # download to data/raw/scifact/
    python -m scripts.download_scifact --force      # re-download even if files exist
"""

import argparse
import io
import sys
import zipfile
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BEIR_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
)

# Destination in the repo
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw" / "scifact"
QRELS_DIR = RAW_DIR / "qrels"

# Files we expect after extraction
EXPECTED_FILES = [
    RAW_DIR / "corpus.jsonl",
    RAW_DIR / "queries.jsonl",
    QRELS_DIR / "test.tsv",
]

CHUNK_SIZE = 1024 * 64   # 64 KB read chunks


def _already_downloaded() -> bool:
    return all(p.exists() for p in EXPECTED_FILES)


def _download_zip(url: str) -> bytes:
    print(f"Downloading: {url}")
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0))
    received = 0
    chunks = []

    for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
        chunks.append(chunk)
        received += len(chunk)
        if total:
            pct = received / total * 100
            bar = "#" * int(pct / 2)
            print(f"\r  [{bar:<50}] {pct:5.1f}%  ({received/1024/1024:.1f} MB)", end="", flush=True)

    print()   # newline after progress bar
    return b"".join(chunks)


def _extract(zip_bytes: bytes) -> None:
    """
    The BEIR zip contains a single top-level directory `scifact/`.
    We strip that prefix and write files directly into RAW_DIR.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    QRELS_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        members = zf.namelist()
        print(f"  Archive contains {len(members)} entries")

        extracted = 0
        for member in members:
            # Strip the leading "scifact/" prefix
            parts = Path(member).parts
            if len(parts) < 2:
                continue                         # skip the root dir entry itself
            relative = Path(*parts[1:])          # e.g. corpus.jsonl, qrels/test.tsv

            dest = RAW_DIR / relative
            dest.parent.mkdir(parents=True, exist_ok=True)

            data = zf.read(member)
            if not data:
                continue                         # skip directory entries
            dest.write_bytes(data)
            print(f"  Extracted: {relative}  ({len(data)/1024:.1f} KB)")
            extracted += 1

    print(f"\n  {extracted} files written to {RAW_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the BEIR SciFact dataset into data/raw/scifact/."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the files already exist.",
    )
    args = parser.parse_args()

    if _already_downloaded() and not args.force:
        print("SciFact files already present. Use --force to re-download.")
        for f in EXPECTED_FILES:
            size_kb = f.stat().st_size / 1024
            print(f"  {f.relative_to(REPO_ROOT)}  ({size_kb:.1f} KB)")
        sys.exit(0)

    print("=" * 60)
    print("  BEIR SciFact — Download")
    print("=" * 60)

    try:
        zip_bytes = _download_zip(BEIR_URL)
    except requests.RequestException as exc:
        print(f"\n[ERROR] Download failed: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"\nExtracting into: {RAW_DIR}")
    _extract(zip_bytes)

    # Final check
    missing = [f for f in EXPECTED_FILES if not f.exists()]
    if missing:
        print("\n[ERROR] These expected files are missing after extraction:", file=sys.stderr)
        for f in missing:
            print(f"  {f}", file=sys.stderr)
        sys.exit(1)

    print("\n[OK] All expected files present:")
    for f in EXPECTED_FILES:
        print(f"  {f.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
