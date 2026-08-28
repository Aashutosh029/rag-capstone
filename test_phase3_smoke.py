"""
Quick manual sanity check, not the Phase 5 eval harness.
Run: python test_phase3_smoke.py
Pulls the first 3 QA pairs from eval/qa_pairs.jsonl, runs them through
answer_query, and prints answer + sources so you can eyeball grounding
before building the full eval pipeline.
"""
import json
import time

from src.generate.config import ACTIVE_MODEL, OLLAMA_ACTIVE_MODE
from src.generate.rag_service import answer_query

QA_PATH = "eval/qa_pairs.jsonl"
N_SAMPLES = 3


def main():
    print(f"Mode: {OLLAMA_ACTIVE_MODE.value} | Model: {ACTIVE_MODEL}\n")

    with open(QA_PATH, "r", encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f][:N_SAMPLES]

    for i, pair in enumerate(pairs, start=1):
        query = pair["question"]
        expected = pair.get("answer", pair.get("expected_answer", "N/A"))

        print(f"--- Q{i}: {query}")
        start = time.time()
        result = answer_query(query, k=5)
        elapsed = time.time() - start

        if result["error"]:
            print(f"ERROR: {result['error']}")
        else:
            print(f"Answer ({elapsed:.1f}s): {result['answer']}")
            print(f"Sources: {[s['doc_title'] for s in result['sources']]}")
        print(f"Expected (reference): {expected}\n")


if __name__ == "__main__":
    main()
