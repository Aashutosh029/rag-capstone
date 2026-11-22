"""
Standalone test script to benchmark BGE-M3 embedding throughput across batch sizes:
- EMBED_BATCH = 32 (baseline reference)
- EMBED_BATCH = 64 (3 batches)
- EMBED_BATCH = 128 (3 batches)

Measures:
- Seconds per batch
- Chunks per second
- Verifies output format (dense 1024-dim float vector, sparse {token_id: weight} dict)
Does NOT modify database or embedder.py.
"""
import json
import os
import sys
import time
from pathlib import Path

import torch
# Match embedder.py CPU thread settings
torch.set_num_threads(8)

from FlagEmbedding import BGEM3FlagModel
from src.chunk.splitter import chunk_document

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_FILE = REPO_ROOT / "data" / "raw" / "scifact" / "corpus.jsonl"


def extract_unprocessed_chunks(needed_chunks: int, start_doc_idx: int = 512) -> list[str]:
    """Read unprocessed documents starting from doc index 512 and chunk them."""
    print(f"Reading corpus documents starting at index {start_doc_idx}...")
    chunks = []
    with CORPUS_FILE.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < start_doc_idx:
                continue
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            title = doc.get("title", "").strip()
            text = doc.get("text", "").strip()
            md_text = f"# {title}\n\n{text}" if title else text
            doc_chunks = chunk_document(
                md_text,
                filepath=f"scifact::{doc['_id']}",
                category="scifact",
                doc_title=title,
            )
            for c in doc_chunks:
                chunks.append(c.chunk_text)
                if len(chunks) >= needed_chunks:
                    print(f"Collected {len(chunks)} real chunks from corpus.")
                    return chunks
    print(f"Collected {len(chunks)} chunks.")
    return chunks


def verify_output_format(output, batch_size: int):
    dense_vecs = output.get("dense_vecs")
    sparse_vecs = output.get("lexical_weights")
    assert dense_vecs is not None, "Missing 'dense_vecs' in output"
    assert sparse_vecs is not None, "Missing 'lexical_weights' in output"
    assert len(dense_vecs) == batch_size, f"Expected {batch_size} dense vecs, got {len(dense_vecs)}"
    assert len(sparse_vecs) == batch_size, f"Expected {batch_size} sparse vecs, got {len(sparse_vecs)}"
    assert len(dense_vecs[0]) == 1024, f"Expected 1024-dim dense vector, got {len(dense_vecs[0])}"
    assert isinstance(sparse_vecs[0], dict), f"Expected dict for sparse vector, got {type(sparse_vecs[0])}"


def run_benchmark():
    # We test:
    # 1 batch of 32 (control)
    # 3 batches of 64 = 192 chunks
    # 3 batches of 128 = 384 chunks
    # Total needed = 32 + 192 + 384 = 608 chunks
    total_needed = 32 + (3 * 64) + (3 * 128)
    all_chunks = extract_unprocessed_chunks(total_needed, start_doc_idx=512)

    print("\nLoading BGE-M3 model (CPU, use_fp16=False)...", flush=True)
    t_load = time.time()
    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)
    print(f"Model loaded in {time.time() - t_load:.1f}s\n", flush=True)

    configs = [
        {"name": "Control (BATCH=32)", "batch_size": 32, "num_batches": 1},
        {"name": "Test (BATCH=64)", "batch_size": 64, "num_batches": 3},
        {"name": "Test (BATCH=128)", "batch_size": 128, "num_batches": 3},
    ]

    offset = 0
    benchmark_summary = []

    for cfg in configs:
        b_size = cfg["batch_size"]
        n_batches = cfg["num_batches"]
        name = cfg["name"]

        print("=" * 65, flush=True)
        print(f"Running {name}: {n_batches} batch(es) of size {b_size}", flush=True)
        print("=" * 65, flush=True)

        batch_times = []
        for b_idx in range(n_batches):
            batch_texts = all_chunks[offset : offset + b_size]
            offset += b_size

            t0 = time.time()
            output = model.encode(
                batch_texts,
                batch_size=b_size,
                max_length=512,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )
            elapsed = time.time() - t0
            batch_times.append(elapsed)

            # Validate format on first batch of each config
            if b_idx == 0:
                verify_output_format(output, len(batch_texts))
                sample_sparse_keys = list(output["lexical_weights"][0].keys())[:5]
                print(f"  [Format Check PASS] Dense shape: {output['dense_vecs'].shape} (dim=1024), "
                      f"Sparse sample tokens: {sample_sparse_keys}", flush=True)

            cps = len(batch_texts) / elapsed
            print(f"  Batch {b_idx + 1}/{n_batches}: {elapsed:.2f}s ({cps:.2f} chunks/sec)", flush=True)

        avg_time = sum(batch_times) / len(batch_times)
        avg_cps = b_size / avg_time
        summary_item = {
            "config": name,
            "batch_size": b_size,
            "avg_time": avg_time,
            "avg_cps": avg_cps,
            "batch_times": batch_times,
        }
        benchmark_summary.append(summary_item)
        print(f"--> {name} Average: {avg_time:.2f}s/batch | {avg_cps:.2f} chunks/sec\n", flush=True)

    print("\n" + "=" * 75, flush=True)
    print("FINAL BENCHMARK COMPARISON", flush=True)
    print("=" * 75, flush=True)
    baseline_cps = 0.68  # User's current ~47s / 32 chunks baseline
    print(f"{'Configuration':<25} {'Batch Size':<12} {'Sec / Batch':<15} {'Chunks / Sec':<15} {'Speedup vs Baseline':<15}")
    print("-" * 75)
    print(f"{'Reported Baseline':<25} {'32':<12} {'~47.00s':<15} {'~0.68':<15} {'1.00x (Ref)':<15}")

    for s in benchmark_summary:
        speedup = s["avg_cps"] / baseline_cps
        print(f"{s['config']:<25} {s['batch_size']:<12} {s['avg_time']:>7.2f}s        {s['avg_cps']:>7.2f}         {speedup:>6.2f}x")
    print("=" * 75, flush=True)


if __name__ == "__main__":
    run_benchmark()
