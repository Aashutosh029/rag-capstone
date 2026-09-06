"""
Reranking layer (Phase 4): cross-encoder re-scoring of RRF-fused candidates
using BGE-reranker-v2-m3, via FlagEmbedding's FlagReranker.

Loaded once as a module-level singleton to avoid repeated model load cost
on every query (model load is the expensive part on CPU, not each score
call, so it must not happen per-request).
"""

import logging
import time
from typing import Any

from FlagEmbedding import FlagReranker

from src.rerank.config import (
    RERANK_DEVICE,
    RERANK_ENABLED,
    RERANK_MODEL_NAME,
    RERANK_NORMALIZE_SCORES,
    RERANK_TOP_K,
    RERANK_USE_FP16,
)

logger = logging.getLogger("kora.baseline")

_reranker_instance: FlagReranker | None = None

# Module-level singleton audit — printed once at import time.
print(f"[TIMING][STARTUP] reranker loaded — BGE-reranker-v2-m3 is a lazy singleton (_reranker_instance). "
      f"Model={RERANK_MODEL_NAME}, device={RERANK_DEVICE}, fp16={RERANK_USE_FP16}, enabled={RERANK_ENABLED}. "
      f"NOT re-instantiated per request.")


def get_reranker() -> FlagReranker:
    """Lazily load and cache the FlagReranker singleton."""
    global _reranker_instance
    if _reranker_instance is None:
        print(f"[TIMING][WARNING] Model reloaded per request: {RERANK_MODEL_NAME}  "
              f"(cold load — this is the FIRST call; subsequent calls will reuse the singleton)")
        logger.info(f"Loading reranker model: {RERANK_MODEL_NAME} (this happens once)")
        start = time.perf_counter()
        logger.info(
            "reranker_load_start wall_timestamp=%s model=%s",
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            RERANK_MODEL_NAME,
        )
        _reranker_instance = FlagReranker(
            RERANK_MODEL_NAME,
            use_fp16=RERANK_USE_FP16,
            device=RERANK_DEVICE,
        )
        elapsed = time.perf_counter() - start
        logger.info(
            "reranker_load_complete wall_timestamp=%s duration_ms=%.3f model=%s",
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            elapsed * 1000,
            RERANK_MODEL_NAME,
        )
        print(f"[TIMING] reranker_model_cold_load: {elapsed:.2f}s  ({RERANK_MODEL_NAME})")
        logger.info(f"Reranker model loaded in {elapsed:.2f}s")
    else:
        print(f"[TIMING] reranker_model_warm: 0.000s  (singleton reused, no reload)")
    return _reranker_instance


def rerank(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int | None = None,
    text_key: str = "text",
) -> list[dict[str, Any]]:
    """
    Re-score and re-order candidates by true query relevance.

    Args:
        query: the user's query string.
        candidates: list of candidate chunk dicts (from RRF fusion). Each
            must contain a text field (default key: "text").
        top_k: how many top-scored candidates to return. Defaults to
            RERANK_TOP_K.
        text_key: dict key holding the chunk text to score against.

    Returns:
        candidates (subset, top_k), each with an added "rerank_score" key,
        sorted descending by that score. If reranking is disabled via
        config, returns the input candidates unchanged (already-truncated
        to top_k by the caller's fallback logic).
    """
    if not RERANK_ENABLED:
        logger.info("Reranking disabled via config; passing candidates through unscored.")
        return candidates[: top_k or RERANK_TOP_K]

    if not candidates:
        return []

    top_k = top_k or RERANK_TOP_K
    reranker_model = get_reranker()

    pairs = [[query, c[text_key]] for c in candidates]

    start = time.perf_counter()
    scores = reranker_model.compute_score(pairs, normalize=RERANK_NORMALIZE_SCORES)
    elapsed = time.perf_counter() - start

    # compute_score returns a float directly (not a list) when given a
    # single pair; normalize to a list so the zip below always works.
    if isinstance(scores, float):
        scores = [scores]

    print(f"[TIMING] reranker_compute_score: {elapsed:.3f}s  ({len(candidates)} pairs)")
    logger.info(f"Reranked {len(candidates)} candidates in {elapsed:.3f}s")

    scored = [
        {**candidate, "rerank_score": float(score)}
        for candidate, score in zip(candidates, scores)
    ]
    scored.sort(key=lambda c: c["rerank_score"], reverse=True)

    return scored[:top_k]