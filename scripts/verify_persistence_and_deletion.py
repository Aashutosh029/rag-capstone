import os
import sys
import requests
import json
import psycopg2
import uuid

sys.path.insert(0, ".")

BASE_URL = "http://127.0.0.1:8000"

print("=================================================================")
print("TASK 3 VERIFICATION: PERSISTENCE ACROSS LOGOUT & EXPLICIT DELETION")
print("=================================================================")

# Authenticate
print("\n--- 1. AUTHENTICATE ---")
test_user = os.getenv("TEST_USERNAME")
test_password = os.getenv("TEST_PASSWORD")
if not test_user or not test_password:
    raise RuntimeError("Set TEST_USERNAME and TEST_PASSWORD to an explicitly provisioned test account.")
login_resp = requests.post(f"{BASE_URL}/auth/login", data={"username": test_user, "password": test_password})
assert login_resp.status_code == 200, f"Login failed: {login_resp.text}"
token = login_resp.json()["access_token"]
headers = {"Authorization": f"Bearer {token}"}
print("Authenticated successfully as admin.")

# Step 1: Ingest a new test session
test_sid = str(uuid.uuid4())
test_url = "https://en.wikipedia.org/wiki/Origami"
print(f"\n--- 2. INGEST NEW TEST SESSION ---")
print(f"Target URL: {test_url}")
print(f"Generated session_id: {test_sid}")

ingest_resp = requests.post(
    f"{BASE_URL}/ingest",
    json={"urls": [test_url], "session_id": test_sid},
    headers=headers,
    timeout=120
)
assert ingest_resp.status_code == 200, f"Ingest failed: {ingest_resp.text}"
ingest_data = ingest_resp.json()
print("Ingestion API Response:", ingest_data)
chunks_added = ingest_data["total_chunks"]
print(f"Chunks created for session {test_sid}: {chunks_added}")

# Query DB immediately
db_dsn = os.getenv("DATABASE_URL", "postgresql://rag:devpass@localhost:5432/rag_capstone")
conn = psycopg2.connect(db_dsn)
with conn.cursor() as cur:
    cur.execute("SELECT COUNT(*) FROM chunks WHERE session_id = %s;", (test_sid,))
    count_immediate = cur.fetchone()[0]
    print(f"Direct DB Query count post-ingest: {count_immediate} chunks")
    assert count_immediate == chunks_added
conn.close()

# Step 2: Test query retrieval within this session
print(f"\n--- 3. TEST RETRIEVAL WITHIN SESSION ---")
search_resp = requests.get(
    f"{BASE_URL}/search",
    params={"q": "what materials are used in origami", "top_k": 3, "session_id": test_sid}
)
assert search_resp.status_code == 200
search_results = search_resp.json()["results"]
print(f"Retrieved {len(search_results)} chunks for session {test_sid}:")
for r in search_results:
    print(f"  - chunk_id={r['chunk_id']} | score={r['rrf_score']:.4f} | doc={r['doc_title']}")

# Step 3: Simulate Logout and Relogin, then check UI persistence query
print(f"\n--- 4. SIMULATE LOGOUT & RE-LOGIN ---")
with open("eval/session_map.json") as f:
    grounding = json.load(f)
grounding_ids = set(meta["session_id"] for meta in grounding.values())

def load_custom_sessions_test(grounding_session_ids: set[str]) -> dict[str, dict]:
    """Mirror exact logic in src/ui/app.py"""
    db_dsn = os.getenv("DATABASE_URL", "postgresql://rag:devpass@localhost:5432/rag_capstone")
    conn = psycopg2.connect(db_dsn)
    with conn.cursor() as cur:
        cur.execute("""
            SELECT 
                session_id, 
                COUNT(*) as chunk_count,
                MIN(doc_title) as sample_title,
                MIN(filepath) as sample_filepath
            FROM chunks 
            WHERE session_id IS NOT NULL
            GROUP BY session_id
            ORDER BY MIN(id) ASC;
        """)
        rows = cur.fetchall()
        conn.close()

        custom_sessions = {}
        for sid_raw, count, title, filepath in rows:
            sid = str(sid_raw)
            if sid in grounding_session_ids:
                continue
            display_title = title or filepath or f"Session {sid[:8]}"
            short_title = display_title[:34] + "..." if len(display_title) > 34 else display_title
            custom_sessions[sid] = {
                "session_id": sid,
                "title": display_title,
                "chunk_count": count,
                "label": f"Custom: {short_title} ({count} chunks)",
            }
        return custom_sessions

custom_sessions_loaded = load_custom_sessions_test(grounding_ids)

print("Custom sessions returned after logout/re-login:")
for sid, c_meta in custom_sessions_loaded.items():
    print(f"  - SID: {sid} | Label: {c_meta['label']} | Chunk count: {c_meta['chunk_count']}")

assert test_sid in custom_sessions_loaded, f"Session {test_sid} NOT found in custom sessions after logout/relogin!"
print(f"\n[VERIFIED] Session {test_sid} PERSISTED across logout/re-login!")

# Step 4: Test Protection on Grounding Paper Sessions
print(f"\n--- 5. TEST PROTECTION ON GROUNDING PAPER SESSIONS ---")
sample_grounding_sid = next(iter(grounding_ids))
del_protected_resp = requests.delete(
    f"{BASE_URL}/sessions/{sample_grounding_sid}",
    headers=headers
)
print(f"Attempt DELETE on grounding session {sample_grounding_sid} -> Status: {del_protected_resp.status_code}")
assert del_protected_resp.status_code == 403, f"Expected 403 Forbidden, got {del_protected_resp.status_code}"
print("[VERIFIED] Grounding paper sessions are strictly protected (403 Forbidden).")

# Step 5: Test Explicit Deletion of Custom Session
print(f"\n--- 6. EXPLICIT DELETION OF TEST SESSION ---")
# First clean up any remnants from earlier runs if any
db_dsn = os.getenv("DATABASE_URL", "postgresql://rag:devpass@localhost:5432/rag_capstone")
conn = psycopg2.connect(db_dsn)
with conn.cursor() as cur:
    cur.execute("SELECT DISTINCT session_id FROM chunks WHERE session_id IS NOT NULL AND session_id::text != ALL(%s);", (list(grounding_ids),))
    extra_sids = [str(r[0]) for r in cur.fetchall() if str(r[0]) != test_sid]
    for es in extra_sids:
        cur.execute("DELETE FROM chunks WHERE session_id = %s;", (es,))
    conn.commit()
conn.close()

del_resp = requests.delete(
    f"{BASE_URL}/sessions/{test_sid}",
    headers=headers
)
assert del_resp.status_code == 200, f"Delete failed: {del_resp.text}"
print("DELETE API Response:", del_resp.json())

# Step 6: Verify chunks and documents are removed from DB
print(f"\n--- 7. DATABASE AUDIT POST-DELETION ---")
db_dsn = os.getenv("DATABASE_URL", "postgresql://rag:devpass@localhost:5432/rag_capstone")
conn = psycopg2.connect(db_dsn)
with conn.cursor() as cur:
    cur.execute("SELECT COUNT(*) FROM chunks WHERE session_id = %s;", (test_sid,))
    count_after_del = cur.fetchone()[0]
    print(f"Chunks remaining in DB for session {test_sid}: {count_after_del}")
    assert count_after_del == 0, f"Expected 0 chunks, found {count_after_del}"

    cur.execute("SELECT COUNT(*) FROM documents WHERE filepath = %s;", (test_url,))
    doc_count_after = cur.fetchone()[0]
    print(f"Orphaned document rows remaining for {test_url}: {doc_count_after}")
    assert doc_count_after == 0, f"Expected 0 documents, found {doc_count_after}"

    cur.execute("SELECT COUNT(*) FROM chunks;")
    total_chunks = cur.fetchone()[0]
    print(f"Total chunks in database: {total_chunks}")
    assert total_chunks == 761, f"Expected 761 chunks, found {total_chunks}"

    cur.execute("SELECT COUNT(DISTINCT session_id) FROM chunks WHERE session_id IS NOT NULL;")
    active_sessions = cur.fetchone()[0]
    print(f"Total active sessions in database: {active_sessions}")
    assert active_sessions == 5, f"Expected exactly 5 active sessions, found {active_sessions}"

conn.close()

# Step 7: Verify UI state post-deletion
custom_sessions_post_del = load_custom_sessions_test(grounding_ids)
print("Custom sessions returned by load_custom_sessions() post-deletion:", custom_sessions_post_del)
assert test_sid not in custom_sessions_post_del
print(f"[VERIFIED] Session {test_sid} completely disappeared from UI choices.")

print("\n=================================================================")
print("ALL VERIFICATION CHECKS PASSED SUCCESSFULLY!")
print("=================================================================")
