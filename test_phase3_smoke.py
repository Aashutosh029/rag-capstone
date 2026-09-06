"""
Quick manual sanity check for the RAG pipeline across grounding paper sessions.
Run: python test_phase3_smoke.py
Pulls 3 representative QA pairs across distinct paper sessions from
eval/session_qa_pairs.jsonl (with real session_ids from eval/session_map.json),
runs them through answer_query(query, k=5, session_id=sid), and prints
answer + sources to verify retrieval, reranking, and generation.
"""
import json
import sys
import time

# Ensure UTF-8 output encoding on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.generate.config import GROQ_ACTIVE_MODEL
from src.generate.rag_service import answer_query

QA_PATH = "eval/session_qa_pairs.jsonl"
SESSION_MAP_PATH = "eval/session_map.json"
TARGET_PAPERS = ["Yu2024", "Song2026", "Caruzzo2026"]


def main():
    print(f"Backend: Groq | Model: {GROQ_ACTIVE_MODEL}\n")

    with open(SESSION_MAP_PATH, "r", encoding="utf-8") as f:
        session_map = json.load(f)

    with open(QA_PATH, "r", encoding="utf-8") as f:
        all_pairs = [json.loads(line) for line in f]

    selected_pairs = []
    for paper in TARGET_PAPERS:
        for p in all_pairs:
            if p.get("source_paper") == paper and not p.get("negative", False):
                if paper in session_map:
                    p["session_id"] = session_map[paper]["session_id"]
                selected_pairs.append(p)
                break

    for i, pair in enumerate(selected_pairs, start=1):
        query = pair["question"]
        session_id = pair["session_id"]
        source_paper = pair.get("source_paper", "Unknown")
        expected = pair.get("answer", pair.get("expected_answer", "N/A"))

        print(f"--- Q{i} [{source_paper} - Session {session_id[:8]}]: {query}")
        start = time.time()
        result = answer_query(query, k=5, session_id=session_id)
        elapsed = time.time() - start

        if result["error"]:
            print(f"ERROR: {result['error']}")
        else:
            print(f"Answer ({elapsed:.1f}s): {result['answer']}")
            print(f"Sources: {[s['doc_title'] for s in result['sources']]}")
        print(f"Expected (reference): {expected}\n")


if __name__ == "__main__":
    main()

