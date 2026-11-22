import requests
import json
import psycopg2
import uuid
import os

BASE_URL = "http://127.0.0.1:8000"

print("=== STEP 1: LOGIN ===")
test_user = os.getenv("TEST_USERNAME")
test_password = os.getenv("TEST_PASSWORD")
if not test_user or not test_password:
    raise RuntimeError("Set TEST_USERNAME and TEST_PASSWORD to an explicitly provisioned test account.")
login_resp = requests.post(f"{BASE_URL}/auth/login", data={"username": test_user, "password": test_password})
print("Login status:", login_resp.status_code)
token = login_resp.json()["access_token"]
headers = {"Authorization": f"Bearer {token}"}

test_sid = str(uuid.uuid4())
test_label = "test-cycle"
print("\n=== STEP 2: INGESTION ===")
print(f"Assigned session_id: {test_sid}")
print(f"Session label: {test_label}")

ingest_resp = requests.post(
    f"{BASE_URL}/ingest",
    json={"urls": ["https://en.wikipedia.org/wiki/Origami"], "session_id": test_sid},
    headers=headers,
    timeout=120
)
print("Ingest status:", ingest_resp.status_code)
ingest_data = ingest_resp.json()
print("Ingest response:", ingest_data)

print("\n=== STEP 3: DATABASE AUDIT (IMMEDIATELY POST-INGEST) ===")
db_dsn = os.getenv("DATABASE_URL", "postgresql://rag:devpass@localhost:5432/rag_capstone")
conn = psycopg2.connect(db_dsn)
with conn.cursor() as cur:
    cur.execute("SELECT COUNT(*), MIN(doc_title) FROM chunks WHERE session_id = %s;", (test_sid,))
    count_post_ingest, sample_title = cur.fetchone()
    print(f"Chunks in DB for session {test_sid}: {count_post_ingest} (Title: {sample_title!r})")
conn.close()

print("\n=== STEP 4 & 5: SIMULATE LOGOUT & RE-LOGIN ===")
# In app.py logout():
# st.session_state['access_token'] = None
# st.session_state['username'] = None
# st.session_state['chat_history'] = []
# st.session_state['custom_sessions'] = {} (cleared in memory)

with open("eval/session_map.json") as f:
    grounding = json.load(f)

# Rebuild UI session_options as app.py does after re-login:
custom_sessions_after_relogin = {}  # cleared client-side on logout
session_options = {}
for cite_key, meta in grounding.items():
    t = meta.get("title", cite_key)[:38]
    label = f"Paper: {t}... ({cite_key})"
    session_options[label] = meta["session_id"]
for name, sid in custom_sessions_after_relogin.items():
    session_options[f"Custom: {name}"] = sid

print("\n=== STEP 6a: UI STATE AFTER RE-LOGIN ===")
print("Dropdown options count:", len(session_options))
print("Is 'test-cycle' present in dropdown options?:", any("test-cycle" in k for k in session_options))
for i, opt in enumerate(session_options.keys(), 1):
    print(f"  {i}. {opt}")

print("\n=== STEP 6b: DATABASE STATE AFTER LOGOUT/RE-LOGIN ===")
db_dsn = os.getenv("DATABASE_URL", "postgresql://rag:devpass@localhost:5432/rag_capstone")
conn = psycopg2.connect(db_dsn)
with conn.cursor() as cur:
    cur.execute("SELECT COUNT(*), MIN(doc_title), MIN(filepath) FROM chunks WHERE session_id = %s;", (test_sid,))
    count_after_logout, title_after, path_after = cur.fetchone()
    print(f"Chunks in DB for session {test_sid}: {count_after_logout}")
    print(f"Title: {title_after!r} | Path: {path_after!r}")

    cur.execute("SELECT COUNT(*) FROM chunks;")
    total_db_chunks = cur.fetchone()[0]
    print(f"Total chunks across all sessions in DB: {total_db_chunks}")

    # Clean up test-cycle
    cur.execute("DELETE FROM chunks WHERE session_id = %s;", (test_sid,))
    cur.execute("DELETE FROM documents WHERE filepath = %s;", ("https://en.wikipedia.org/wiki/Origami",))
    conn.commit()

conn.close()
print("\n(Temporary test-cycle data cleaned up after verification)")
