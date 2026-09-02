import json
import os
import psycopg2
from src.generate.rag_service import answer_query

def main():
    print("=" * 60)
    print("1. DATABASE INTEGRITY VERIFICATION")
    print("=" * 60)
    db_url = os.getenv("DATABASE_URL", "postgresql://rag:devpass@localhost:5432/rag_capstone")
    conn = psycopg2.connect(db_url)
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM chunks WHERE session_id IS NULL;")
        null_chunks = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM chunks WHERE session_id IS NOT NULL;")
        session_chunks = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM documents;")
        docs_count = cur.fetchone()[0]

        print(f"chunks where session_id IS NULL     : {null_chunks}")
        print(f"chunks where session_id IS NOT NULL : {session_chunks}")
        print(f"total documents in DB               : {docs_count}")

        with open("eval/session_map.json", "r", encoding="utf-8") as f:
            session_map = json.load(f)

        print("\nGrounding Session Counts:")
        total_grounding = 0
        for key, meta in session_map.items():
            sid = meta["session_id"]
            cur.execute("SELECT COUNT(*) FROM chunks WHERE session_id = %s;", (sid,))
            cnt = cur.fetchone()[0]
            total_grounding += cnt
            print(f"  • {key:12} ({sid}): {cnt} chunks (expected {meta['n_chunks']})")
        print(f"Total Grounding Chunks: {total_grounding} (expected 234)")
    conn.close()

    print("\n" + "=" * 60)
    print("2. UI DROPDOWN & DEFAULT SELECTION SIMULATION")
    print("=" * 60)
    with open("eval/session_map.json", "r", encoding="utf-8") as f:
        grounding_papers = json.load(f)

    # Mimic app.py logic
    session_options = {}
    for cite_key, meta in grounding_papers.items():
        label = f"Paper: {meta.get('title', cite_key)[:38]}... ({cite_key})"
        session_options[label] = meta["session_id"]

    options_list = list(session_options.keys())
    print(f"Total dropdown options count: {len(options_list)}")
    print("Dropdown entries:")
    for idx, opt in enumerate(options_list, start=1):
        print(f"  [{idx}] {opt} -> session_id: {session_options[opt]}")

    default_selection = options_list[0]
    default_sid = session_options[default_selection]
    print(f"\nDefault Selected Option: '{default_selection}'")
    print(f"Default Active session_id: '{default_sid}'")
    is_irany = default_sid == grounding_papers["Irany2026"]["session_id"]
    print(f"Is default session Irany2026?: {is_irany}")

    print("\n" + "=" * 60)
    print("3. LIVE RETRIEVAL & GENERATION TEST (Irany2026)")
    print("=" * 60)
    test_query = "What framework does the paper propose for evidence-grounded RAG?"
    print(f"Query: {test_query}")
    print(f"Target Session: Irany2026 ({default_sid})")

    result = answer_query(query=test_query, k=5, session_id=default_sid)
    print("\nGeneration Backend:", result.get("generation_backend"), flush=True)
    print("Answer:", flush=True)
    print("-" * 50, flush=True)
    print(result.get("answer"), flush=True)
    print("-" * 50, flush=True)
    print(f"Sources returned: {len(result.get('sources', []))} chunks", flush=True)
    for i, s in enumerate(result.get("sources", []), 1):
        heading = f" > {s.get('heading')}" if s.get('heading') else ""
        print(f"  [{i}] {s.get('doc_title')}{heading} ({s.get('filepath')})", flush=True)

if __name__ == "__main__":
    main()
