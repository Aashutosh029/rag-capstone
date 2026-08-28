"""
Live end-to-end verification script for local Ollama generation (Phi-3 Mini).
Measures exact latency, response text, and verifies backend attribution.
"""
import json
import os
import sys
import time

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath("."))

# Enforce local generation mode
os.environ["GENERATION_BACKEND"] = "local"
os.environ["OLLAMA_BASE_URL"] = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
os.environ["LOCAL_MODEL"] = "phi3"

from src.generate.rag_service import answer_query

QUERY = "How do you declare a path parameter in FastAPI?"

print(f"=== LIVE LOCAL GENERATION TEST (Ollama / Phi-3 Mini) ===")
print(f"Query: {QUERY}")
print(f"Backend Env: GENERATION_BACKEND={os.environ['GENERATION_BACKEND']}")
print(f"Ollama URL: {os.environ['OLLAMA_BASE_URL']}")
print(f"Model: {os.environ['LOCAL_MODEL']}")
print("Calling answer_query()...\n", flush=True)

start_time = time.time()
response = answer_query(QUERY, k=5)
elapsed = time.time() - start_time

print(f"=== TEST RESULT ===")
print(f"Status: {'SUCCESS' if response['error'] is None else 'FAILED'}")
print(f"Latency: {elapsed:.2f} seconds")
print(f"Generation Backend Tag: {response.get('generation_backend')}")
print(f"\n--- Generated Answer ---")
print(response.get("answer"))
print(f"\n--- Full Response JSON ---")
print(json.dumps(response, indent=2))
