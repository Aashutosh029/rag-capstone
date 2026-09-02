"""
Migrate RAG Capstone database from Dockerized rag-pg to local PostgreSQL instance.
"""
import os
import psycopg2
import psycopg2.extras

def get_docker_conn():
    for dsn in ["postgresql://rag:devpass@postgres:5432/rag_capstone", "postgresql://rag:devpass@localhost:5433/rag_capstone"]:
        try:
            return psycopg2.connect(dsn)
        except Exception:
            continue
    raise Exception("Could not connect to Docker Postgres database.")

def get_local_conn():
    for dsn in ["postgresql://rag:devpass@host.docker.internal:5432/rag_capstone", "postgresql://rag:devpass@localhost:5432/rag_capstone"]:
        try:
            return psycopg2.connect(dsn)
        except Exception:
            continue
    raise Exception("Could not connect to Local Postgres database.")

def migrate():
    print("=" * 60)
    print("MIGRATING FROM DOCKER DB TO LOCAL POSTGRES")
    print("=" * 60)

    # 1. Connect to Docker DB and audit
    docker_conn = get_docker_conn()
    with docker_conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT COUNT(*) FROM chunks WHERE session_id IS NULL;")
        null_chunks = cur.fetchone()["count"]
        cur.execute("SELECT COUNT(*) FROM chunks WHERE session_id IS NOT NULL;")
        session_chunks = cur.fetchone()["count"]
        cur.execute("SELECT COUNT(*) FROM documents;")
        doc_count = cur.fetchone()["count"]
        cur.execute("SELECT COUNT(*) FROM users;")
        user_count = cur.fetchone()["count"]

        cur.execute("SELECT * FROM documents ORDER BY id;")
        docs = cur.fetchall()

        cur.execute("SELECT * FROM chunks ORDER BY id;")
        chunks = cur.fetchall()

        cur.execute("SELECT * FROM users ORDER BY id;")
        users = cur.fetchall()

    docker_conn.close()

    print(f"Docker DB Pre-migration audit:")
    print(f"  - documents: {doc_count}")
    print(f"  - chunks (session_id IS NOT NULL): {session_chunks}")
    print(f"  - chunks (session_id IS NULL): {null_chunks}")
    print(f"  - users: {user_count}")

    # 2. Connect to local DB and initialize schema
    local_conn = get_local_conn()
    with local_conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        # Create schema
        cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id SERIAL PRIMARY KEY,
                filepath TEXT NOT NULL UNIQUE,
                doc_title TEXT,
                category TEXT,
                raw_content TEXT,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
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
                dense_vector vector(1024),
                sparse_vector jsonb,
                token_count INT,
                session_id UUID DEFAULT NULL,
                source_url TEXT DEFAULT NULL,
                page_title TEXT DEFAULT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            );
        """)

        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_category ON chunks(category);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_filepath ON chunks(filepath);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_title ON chunks(doc_title);")
        cur.execute("CREATE INDEX IF NOT EXISTS chunks_dense_vector_idx ON chunks USING hnsw (dense_vector vector_cosine_ops);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_session_id ON chunks (session_id) WHERE session_id IS NOT NULL;")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                username VARCHAR(255) UNIQUE NOT NULL,
                hashed_password VARCHAR(255) NOT NULL,
                created_at TIMESTAMP NOT NULL DEFAULT NOW()
            );
        """)

        # Clean existing rows if any
        cur.execute("TRUNCATE chunks, documents, users RESTART IDENTITY CASCADE;")

        # Copy users
        for u in users:
            cur.execute(
                "INSERT INTO users (id, username, hashed_password, created_at) VALUES (%s, %s, %s, %s);",
                (u["id"], u["username"], u["hashed_password"], u["created_at"])
            )

        # Copy documents
        for d in docs:
            cur.execute(
                "INSERT INTO documents (id, filepath, doc_title, category, raw_content, created_at) VALUES (%s, %s, %s, %s, %s, %s);",
                (d["id"], d["filepath"], d["doc_title"], d["category"], d["raw_content"], d["created_at"])
            )

        # Copy chunks
        for c in chunks:
            cur.execute(
                """
                INSERT INTO chunks (
                    id, document_id, heading, chunk_text, parent_text, chunk_index,
                    filepath, category, doc_title, dense_vector, sparse_vector,
                    token_count, session_id, source_url, page_title, created_at
                ) VALUES (
                    %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s::vector, %s::jsonb,
                    %s, %s, %s, %s, %s
                );
                """,
                (
                    c["id"], c["document_id"], c["heading"], c["chunk_text"], c["parent_text"], c["chunk_index"],
                    c["filepath"], c["category"], c["doc_title"], c["dense_vector"],
                    psycopg2.extras.Json(c["sparse_vector"]) if c["sparse_vector"] else None,
                    c["token_count"], c["session_id"], c["source_url"], c["page_title"], c["created_at"]
                )
            )

        local_conn.commit()

        # 3. Verify restored data
        cur.execute("SELECT COUNT(*) FROM chunks WHERE session_id IS NOT NULL;")
        restored_chunks = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM documents;")
        restored_docs = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM users;")
        restored_users = cur.fetchone()[0]

    local_conn.close()

    print(f"\nLocal DB Post-migration verification:")
    print(f"  - documents restored: {restored_docs} (matches: {restored_docs == doc_count})")
    print(f"  - chunks restored: {restored_chunks} (matches: {restored_chunks == session_chunks})")
    print(f"  - users restored: {restored_users} (matches: {restored_users == user_count})")
    print("Migration completed successfully!")
    return True

if __name__ == "__main__":
    migrate()
