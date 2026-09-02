"""
Script to seed/ingest all 5 grounding papers defined in eval/session_map.json.
Skips any paper already present with the expected chunk count.
"""
import json
import psycopg2
from src.retrieve.hybrid_retriever import get_connection
from src.ingest.url_ingest import ingest_url

SESSION_MAP_PATH = "eval/session_map.json"

def seed_papers():
    with open(SESSION_MAP_PATH, "r", encoding="utf-8") as f:
        session_map = json.load(f)

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            for name, meta in session_map.items():
                sid = meta["session_id"]
                url = meta["source_url"]
                expected = meta["n_chunks"]

                cur.execute("SELECT COUNT(*) FROM chunks WHERE session_id = %s;", (sid,))
                current_cnt = cur.fetchone()[0]

                if current_cnt == expected:
                    print(f"[{name}] Already ingested: {current_cnt}/{expected} chunks. Skipping.")
                    continue

                if current_cnt > 0 and current_cnt != expected:
                    print(f"[{name}] Chunk count mismatch ({current_cnt} vs expected {expected}). Deleting and re-ingesting...")
                    cur.execute("DELETE FROM chunks WHERE session_id = %s;", (sid,))
                    conn.commit()

                print(f"[{name}] Ingesting {url} for session {sid} (expected {expected} chunks)...", flush=True)
                res = ingest_url(url, session_id=sid, conn=conn)
                print(f"[{name}] Result: {res}", flush=True)
    finally:
        conn.close()

if __name__ == "__main__":
    seed_papers()
