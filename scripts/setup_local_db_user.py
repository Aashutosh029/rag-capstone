"""
Set up 'rag' role and 'rag_capstone' database on local PostgreSQL.
"""
import os
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT

def setup_db(superuser_password=""):
    hosts = ["host.docker.internal", "localhost", "127.0.0.1"]
    passwords = [superuser_password, "devpass", "postgres", "admin", "root", ""] if superuser_password else ["devpass", "postgres", "admin", "root", ""]
    conn = None
    connected_host = None
    for host in hosts:
        if conn:
            break
        for pwd in passwords:
            dsn = f"postgresql://postgres:{pwd}@{host}:5432/postgres" if pwd else f"postgresql://postgres@{host}:5432/postgres"
            try:
                conn = psycopg2.connect(dsn)
                connected_host = host
                print(f"Connected to local postgres on {host}:5432 with password: {pwd or '(empty)'}")
                break
            except Exception:
                continue

    if not conn:
        print("ERROR: Could not connect to local postgres as superuser. Please check password.")
        return False

    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    with conn.cursor() as cur:
        # Create user rag if not exists
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = 'rag';")
        if not cur.fetchone():
            cur.execute("CREATE USER rag WITH PASSWORD 'devpass' SUPERUSER CREATEDB;")
            print("Created user 'rag'.")
        else:
            cur.execute("ALTER USER rag WITH PASSWORD 'devpass' SUPERUSER;")
            print("Updated user 'rag' password.")

        # Create database rag_capstone if not exists
        cur.execute("SELECT 1 FROM pg_database WHERE datname = 'rag_capstone';")
        if not cur.fetchone():
            cur.execute("CREATE DATABASE rag_capstone OWNER rag;")
            print("Created database 'rag_capstone'.")
        else:
            print("Database 'rag_capstone' already exists.")

    conn.close()
    return True

if __name__ == "__main__":
    setup_db()
