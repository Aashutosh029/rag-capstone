"""
One-off refusal behavior test: sends an unanswerable question through the
RAG pipeline to check whether the model correctly refuses per SYSTEM_PROMPT
("I don't have enough information...") or hallucinates.

Run: python test_refusal.py
"""
from src.generate.config import ACTIVE_MODEL, OLLAMA_ACTIVE_MODE
from src.generate.rag_service import answer_query

UNANSWERABLE_QUERIES = [
    "How do I deploy FastAPI to AWS Lambda with a custom VPC?",
    "What is the recommended way to set up Kubernetes autoscaling for a FastAPI app?",
]


def main():
    print(f"Mode: {OLLAMA_ACTIVE_MODE.value} | Model: {ACTIVE_MODEL}\n")

    for i, query in enumerate(UNANSWERABLE_QUERIES, start=1):
        print(f"--- Refusal Test {i}: {query}")
        result = answer_query(query, k=5)

        if result["error"]:
            print(f"ERROR: {result['error']}")
        else:
            print(f"Answer: {result['answer']}")
            print(f"Sources: {[s['doc_title'] for s in result['sources']]}")

        # Check if the model refused
        answer = (result.get("answer") or "").lower()
        refused = "don't have enough information" in answer
        print(f"Refused correctly: {'YES' if refused else 'NO'}")
        print()


if __name__ == "__main__":
    main()
