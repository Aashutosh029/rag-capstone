import json
import os
import psycopg2

def main():
    db_url = os.getenv("DATABASE_URL", "postgresql://rag:devpass@localhost:5432/rag_capstone")
    conn = psycopg2.connect(db_url)
    with conn.cursor() as cur:
        # Check counts before
        cur.execute("SELECT COUNT(*) FROM chunks WHERE session_id IS NULL;")
        chunks_null_before = cur.fetchone()[0]
        
        cur.execute("SELECT COUNT(*) FROM chunks WHERE session_id IS NOT NULL;")
        chunks_session_before = cur.fetchone()[0]
        
        cur.execute("SELECT COUNT(*) FROM documents;")
        docs_before = cur.fetchone()[0]
        
        print(f"BEFORE DELETION:")
        print(f"  chunks (session_id IS NULL): {chunks_null_before}")
        print(f"  chunks (session_id IS NOT NULL): {chunks_session_before}")
        print(f"  documents total: {docs_before}")
        
        # Execute deletion
        cur.execute("DELETE FROM chunks WHERE session_id IS NULL;")
        chunks_deleted = cur.rowcount
        
        cur.execute("""
            DELETE FROM documents 
            WHERE id NOT IN (SELECT DISTINCT document_id FROM chunks);
        """)
        docs_deleted = cur.rowcount
        
        conn.commit()
        print(f"\nDELETION RESULTS:")
        print(f"  chunks deleted: {chunks_deleted}")
        print(f"  documents deleted: {docs_deleted}")
        
        # Check counts after
        cur.execute("SELECT COUNT(*) FROM chunks WHERE session_id IS NULL;")
        chunks_null_after = cur.fetchone()[0]
        
        cur.execute("SELECT COUNT(*) FROM chunks WHERE session_id IS NOT NULL;")
        chunks_session_after = cur.fetchone()[0]
        
        cur.execute("SELECT COUNT(*) FROM documents;")
        docs_after = cur.fetchone()[0]
        
        print(f"\nAFTER DELETION:")
        print(f"  chunks (session_id IS NULL): {chunks_null_after}")
        print(f"  chunks (session_id IS NOT NULL): {chunks_session_after}")
        print(f"  documents total: {docs_after}")
        
        # Check 5 grounding papers
        with open("eval/session_map.json", "r", encoding="utf-8") as f:
            session_map = json.load(f)
        
        print("\nGROUNDING PAPERS AUDIT:")
        total_grounding = 0
        for key, info in session_map.items():
            sid = info["session_id"]
            expected = info["n_chunks"]
            cur.execute("SELECT COUNT(*) FROM chunks WHERE session_id = %s;", (sid,))
            cnt = cur.fetchone()[0]
            total_grounding += cnt
            status = "MATCH" if cnt == expected else "MISMATCH"
            print(f"  {key:12} ({sid}): {cnt:2d} chunks (expected {expected:2d}) -> {status}")
        print(f"Total Grounding Chunks: {total_grounding} (expected 234)")

    conn.close()

if __name__ == "__main__":
    main()
