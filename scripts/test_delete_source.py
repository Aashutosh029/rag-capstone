"""
Smoke test for DELETE /sessions/{session_id}/sources endpoint.

Steps:
1. Login as admin and get JWT token
2. Ingest a test URL into a fresh session
3. Verify chunks exist for the URL
4. Delete via per-source endpoint
5. Verify chunks are gone but session_id reference is clean
6. Attempt to delete a protected session source (expect 403)
"""
import os, uuid, requests, psycopg2

BASE_URL  = os.getenv("API_BASE_URL", "http://localhost:8000")
LOCAL_DSN = os.getenv("DATABASE_URL",  "postgresql://rag:devpass@localhost:5432/rag_capstone")
TEST_URL  = "https://arxiv.org/abs/1706.03762"  # Attention is All You Need — small, fast

# ── 1. Auth ──────────────────────────────────────────────────────────────────
test_user = os.getenv("TEST_USERNAME")
test_password = os.getenv("TEST_PASSWORD")
if not test_user or not test_password:
    raise RuntimeError("Set TEST_USERNAME and TEST_PASSWORD to an explicitly provisioned test account.")
resp = requests.post(f"{BASE_URL}/auth/login", data={"username": test_user, "password": test_password})
assert resp.status_code == 200, f"Login failed: {resp.text}"
token   = resp.json()["access_token"]
headers = {"Authorization": f"Bearer {token}"}
print(f"[1] Auth OK — token obtained")

# ── 2. Ingest into a fresh session ───────────────────────────────────────────
test_sid = str(uuid.uuid4())
print(f"[2] Ingesting {TEST_URL} into session {test_sid} …")
resp = requests.post(
    f"{BASE_URL}/ingest",
    json={"urls": [TEST_URL], "session_id": test_sid},
    headers=headers,
    timeout=120,
)
assert resp.status_code == 200, f"Ingest failed: {resp.text}"
data = resp.json()
ingested = data["ingested"]
assert len(ingested) == 1, f"Expected 1 ingested item, got {ingested}"
n_chunks  = ingested[0]["n_chunks"]
final_url = ingested[0]["url"]       # may differ from TEST_URL if arXiv-normalised
print(f"   Ingested {n_chunks} chunks, normalized URL: {final_url}")

# ── 3. Verify chunks in DB directly ─────────────────────────────────────────
conn = psycopg2.connect(LOCAL_DSN)
with conn.cursor() as cur:
    cur.execute(
        "SELECT COUNT(*) FROM chunks WHERE session_id = %s AND source_url = %s;",
        (test_sid, final_url),
    )
    db_count = cur.fetchone()[0]
conn.close()
assert db_count == n_chunks, f"DB count {db_count} ≠ ingest count {n_chunks}"
print(f"[3] DB confirms {db_count} chunks for source URL")

# ── 4. Delete via per-source endpoint ────────────────────────────────────────
print(f"[4] Calling DELETE /sessions/{test_sid}/sources …")
resp = requests.delete(
    f"{BASE_URL}/sessions/{test_sid}/sources",
    json={"source_url": final_url},
    headers=headers,
)
assert resp.status_code == 200, f"Source delete failed ({resp.status_code}): {resp.text}"
del_data = resp.json()
print(f"   Response: {del_data}")
assert del_data["status"]         == "deleted"
assert del_data["chunks_deleted"] == n_chunks,  f"Deleted {del_data['chunks_deleted']} ≠ {n_chunks}"
assert del_data["source_url"]     == final_url

# ── 5. Verify DB is clean ─────────────────────────────────────────────────────
conn = psycopg2.connect(LOCAL_DSN)
with conn.cursor() as cur:
    cur.execute(
        "SELECT COUNT(*) FROM chunks WHERE session_id = %s;",
        (test_sid,),
    )
    remaining = cur.fetchone()[0]
    cur.execute(
        "SELECT COUNT(*) FROM documents WHERE filepath = %s;",
        (final_url,),
    )
    orphan_docs = cur.fetchone()[0]
conn.close()
assert remaining   == 0, f"Expected 0 remaining chunks, found {remaining}"
assert orphan_docs == 0, f"Orphan document row still exists for {final_url}"
print(f"[5] DB clean — 0 chunks remaining, 0 orphan documents")

# ── 6. Protected session should return 403 ───────────────────────────────────
import json
with open("eval/session_map.json") as f:
    protected_sid = next(iter(json.load(f).values()))["session_id"]

resp = requests.delete(
    f"{BASE_URL}/sessions/{protected_sid}/sources",
    json={"source_url": "https://arxiv.org/html/2605.01664"},
    headers=headers,
)
assert resp.status_code == 403, f"Expected 403 for protected session, got {resp.status_code}: {resp.text}"
print(f"[6] 403 correctly returned for protected session {protected_sid[:8]}…")

# ── 7. Non-existent source should return 404 ─────────────────────────────────
fresh_sid = str(uuid.uuid4())
resp = requests.delete(
    f"{BASE_URL}/sessions/{fresh_sid}/sources",
    json={"source_url": "https://nonexistent.example.com/paper"},
    headers=headers,
)
assert resp.status_code == 404, f"Expected 404, got {resp.status_code}: {resp.text}"
print(f"[7] 404 correctly returned for unknown session+source combination")

print("\n✅  All smoke tests passed — DELETE /sessions/{{id}}/sources is working correctly.")
