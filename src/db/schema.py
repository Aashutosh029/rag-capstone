import psycopg2
import os
from dotenv import load_dotenv

load_dotenv()

def get_connection():
    return psycopg2.connect(os.getenv("DATABASE_URL"))

def create_schema():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id SERIAL PRIMARY KEY,
            filepath TEXT NOT NULL,
            doc_title TEXT,
            category TEXT,
            raw_content TEXT,
            created_at TIMESTAMP DEFAULT NOW()
        );
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id SERIAL PRIMARY KEY,
            document_id INT REFERENCES documents(id) ON DELETE CASCADE,
            heading TEXT,
            chunk_text TEXT NOT NULL,
            parent_text TEXT NOT NULL,
            chunk_index INT,
            filepath TEXT,
            category TEXT,
            doc_title TEXT,
            token_count INT,
            embedding_dense vector(1024),
            created_at TIMESTAMP DEFAULT NOW()
        );
    """)

    # Indexes for Tier 1 metadata filtering (locked decision)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_category ON chunks(category);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_filepath ON chunks(filepath);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_title ON chunks(doc_title);")

    conn.commit()
    cur.close()
    conn.close()
    print("Schema created successfully.")

if __name__ == "__main__":
    create_schema()