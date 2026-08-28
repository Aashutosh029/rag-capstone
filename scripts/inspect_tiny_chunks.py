"""Inspect chunks under 15 tokens to decide keep/drop."""
import glob
from pathlib import Path
from src.chunk.splitter import chunk_document

RAW_DIR = "data/raw/tutorial"
for fp in glob.glob(f"{RAW_DIR}/**/*.md", recursive=True):
    with open(fp, encoding="utf-8") as f:
        text = f.read()
    chunks = chunk_document(text, filepath=fp, category="tutorial",
                            doc_title=Path(fp).stem)
    for c in chunks:
        if c.token_count < 15:
            print(f"\n{'='*60}")
            print(f"FILE: {fp}")
            print(f"HEADING: {c.heading}")
            print(f"TOKENS: {c.token_count}")
            print(f"TEXT:\n'''{c.chunk_text}'''")
            print(f"{'='*60}")
