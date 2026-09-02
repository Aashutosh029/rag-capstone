"""
Configuration for the reranking layer (Phase 4).

BGE-reranker-v2-m3 is a cross-encoder: scores (query, passage) pairs directly,
rather than embedding them into a shared vector space. This makes it slower
per-pair than retrieval but much more precise at judging true relevance —
which is why it only runs on the small top-N candidate set from RRF fusion,
not the full corpus.
"""

import os

RERANK_MODEL_NAME = os.getenv("RERANK_MODEL_NAME", "BAAI/bge-reranker-v2-m3")

# How many RRF-fused candidates to feed into the reranker.
# Changed from 15 → 8 (P7, 01 Sep 2026): CPU reranker latency benchmark showed
# ~60s median at top_n=15 vs ~30s at top_n=8 with equivalent answer quality on
# 5/5 live test queries (identical or equivalent grounding chunks in all cases).
# top_n=5 rejected — caused a hard refusal on Q1 and silently dropped the
# "Future work" section on Q4. More threads (t=8) rejected — 11% slower due to
# memory-bandwidth saturation. fp16 on CPU rejected — 9% slower, software
# emulation only (no AVX512-FP16). See DECISIONS.md [P7 Reranker] for full data.
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "8"))

# How many reranked results to pass on to the LLM prompt builder.
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))

# CPU-only: fp16 offers no benefit without CUDA and can even be slower
# on some CPU backends due to emulation, so keep this False.
RERANK_USE_FP16 = False

RERANK_DEVICE = os.getenv("RERANK_DEVICE", "cpu")

# Whether to apply sigmoid normalization to raw cross-encoder scores,
# mapping them to a [0, 1] relevance range instead of raw logits.
RERANK_NORMALIZE_SCORES = True

# Global on/off switch for the reranking stage. Defaults to True (the
# locked "always-on" decision), but can be flipped to False without a
# code change if standalone latency testing forces the opt-in fallback.
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() == "true"