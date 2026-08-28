import glob
from pathlib import Path
from src.chunk.splitter import chunk_document
from src.db.loader import load_all

RAW_DIR = "data/raw/tutorial"

def infer_category(filepath: str) -> str:
    return "tutorial"

def infer_doc_title(filepath: str) -> str:
    return Path(filepath).stem.replace("-", " ").replace("_", " ").title()

def run():
    md_files = glob.glob(f"{RAW_DIR}/**/*.md", recursive=True)
    print(f"Found {len(md_files)} markdown files\n")

    chunks_by_file = {}
    for fp in md_files:
        with open(fp, "r", encoding="utf-8") as f:
            raw = f.read()

        doc_title = infer_doc_title(fp)
        category = infer_category(fp)
        chunks = chunk_document(raw, filepath=fp, category=category, doc_title=doc_title)

        chunks_by_file[fp] = (doc_title, category, raw, chunks)

    total = sum(len(v[3]) for v in chunks_by_file.values())
    print(f"Total chunks to load: {total}\n")
    load_all(chunks_by_file)

if __name__ == "__main__":
    run()