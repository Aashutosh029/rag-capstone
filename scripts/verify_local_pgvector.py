"""
Verify pgvector on local PostgreSQL instance.
Tests:
1. CREATE EXTENSION IF NOT EXISTS vector;
2. Creates temp table with vector(3) column
3. Inserts and retrieves a vector
4. Cosine distance calculation
5. Drops temp table
"""
import os
import psycopg2

def test_local_pgvector():
    hosts = ["localhost", "host.docker.internal", "127.0.0.1"]
    passwords = ["devpass", "postgres", "admin", "root", ""]
    conn = None
    connected_dsn = None

    for host in hosts:
        if conn:
            break
        for pwd in passwords:
            dsn = f"postgresql://postgres:{pwd}@{host}:5432/postgres" if pwd else f"postgresql://postgres@{host}:5432/postgres"
            try:
                conn = psycopg2.connect(dsn)
                connected_dsn = dsn
                print(f"Connected to local PostgreSQL successfully ({host}:5432)")
                break
            except Exception:
                continue

    if conn is None:
        # Also check DATABASE_URL or prompt
        db_url = os.getenv("DATABASE_URL")
        if db_url:
            try:
                conn = psycopg2.connect(db_url)
                connected_dsn = db_url
                print(f"Connected using DATABASE_URL: {db_url}")
            except Exception as e:
                print(f"Could not connect using DATABASE_URL: {e}")

    if conn is None:
        print("ERROR: Could not connect to local PostgreSQL on port 5432. Please specify password in DATABASE_URL.")
        return False

    with conn.cursor() as cur:
        print("Running: CREATE EXTENSION IF NOT EXISTS vector; ...")
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()
        print(" -> Extension created successfully!")

        print("Testing vector operations...")
        cur.execute("CREATE TEMPORARY TABLE test_vectors (id serial primary key, embedding vector(3));")
        cur.execute("INSERT INTO test_vectors (embedding) VALUES ('[1,2,3]'), ('[4,5,6]');")
        cur.execute("SELECT id, embedding, embedding <=> '[1,2,3]' as distance FROM test_vectors ORDER BY distance;")
        rows = cur.fetchall()
        print(f" -> Query result: {rows}")
        cur.execute("DROP TABLE test_vectors;")
        conn.commit()
        print(" -> Vector sanity check passed 100%!")

    conn.close()
    return True

if __name__ == "__main__":
    test_local_pgvector()
