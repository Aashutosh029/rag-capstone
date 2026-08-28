"""Download BGE-M3 and BGE-Reranker-v2-M3 into the HuggingFace cache.

Run inside a Linux container with the hf_cache volume mounted.
Sets a very long timeout and retries to handle slow/flaky connections.
"""
import os
import time

# Disable timeout entirely for large file downloads
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "0"

from huggingface_hub import snapshot_download

models = [
    "BAAI/bge-m3",
    "BAAI/bge-reranker-v2-m3",
]

for model_id in models:
    for attempt in range(1, 6):
        try:
            print(f"[Attempt {attempt}/5] Downloading {model_id} ...", flush=True)
            path = snapshot_download(
                repo_id=model_id,
                max_workers=1,   # single-threaded: more stable on slow connections
            )
            print(f"  -> cached at {path}", flush=True)
            break
        except Exception as e:
            print(f"  Error: {e}", flush=True)
            if attempt < 5:
                wait = attempt * 10
                print(f"  Retrying in {wait}s ...", flush=True)
                time.sleep(wait)
            else:
                raise

print("All models downloaded successfully.")
