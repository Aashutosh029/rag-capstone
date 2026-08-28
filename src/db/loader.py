import psycopg2
import os
from dotenv import load_dotenv
from src.chunk.splitter import Chunk

load_dotenv()

def get_connection():
    return psycopg2.connect(os.getenv("DATABASE_URL"))

def insert_document(cur, filepath: str, doc_title: str,
                    category: str, raw_content: str) -> int:
    cur.execute("""
        INSERT INTO documents (filepath, doc_title, category, raw_content)
        VALUES (%s, %s, %s, %s)
        RETURNING id;
    """, (filepath, doc_title, category, raw_content))
    return cur.fetchone()[0]

def insert_chunks(cur, chunks: list[Chunk], document_id: int):
    for chunk in chunks:
        cur.execute("""
            INSERT INTO chunks
                (document_id, heading, chunk_text, parent_text,
                 chunk_index, filepath, category, doc_title, token_count)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
        """, (
            document_id,
            chunk.heading,
            chunk.chunk_text,
            chunk.parent_text,
            chunk.chunk_index,
            chunk.filepath,
            chunk.category,
            chunk.doc_title,
            chunk.token_count,
        ))

def load_all(chunks_by_file: dict[str, tuple[str, str, str, list[Chunk]]]):
    """
    chunks_by_file: { filepath: (doc_title, category, raw_content, [Chunk, ...]) }
    """
    conn = get_connection()
    cur = conn.cursor()

    total_chunks = 0
    for filepath, (doc_title, category, raw_content, chunks) in chunks_by_file.items():
        doc_id = insert_document(cur, filepath, doc_title, category, raw_content)
        insert_chunks(cur, chunks, doc_id)
        total_chunks += len(chunks)
        print(f"  Loaded {len(chunks):>3} chunks — {doc_title}")

    conn.commit()
    cur.close()
    conn.close()
    print(f"\nDone. {total_chunks} chunks across {len(chunks_by_file)} documents.")
