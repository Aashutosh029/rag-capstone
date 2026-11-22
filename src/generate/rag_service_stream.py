"""
Streaming variant of the RAG query pipeline.

Yields newline-delimited JSON (NDJSON) strings — one per stage transition —
so the HTTP layer can flush them to the client in real time:

    {"stage": "retrieving"}
    {"stage": "reranking"}
    {"stage": "generating"}
    {"stage": "done", "answer": "...", "sources": [...], ...}

    # on any exception:
    {"stage": "error", "detail": "..."}

The original answer_query() in rag_service.py is NOT modified; all direct
Python callers (eval scripts, unit tests) continue working as-is.
"""

import json
import logging
import time
import uuid
from collections.abc import Generator

from src.generate.generator import generate
from src.generate.prompt_builder import SYSTEM_PROMPT, RetrievedChunk, build_prompt
from src.rerank.config import RERANK_TOP_N
from src.rerank.reranker import rerank
from src.retrieve.hybrid_retriever import hybrid_retrieve


baseline_logger = logging.getLogger("kora.baseline")


def answer_query_stream(
    query: str,
    k: int = 5,
    session_id: str | None = None,
) -> Generator[str, None, None]:
    """
    Generator that runs the full RAG pipeline and yields NDJSON stage events.

    Each yielded string is a complete JSON object followed by a newline,
    suitable for direct streaming to an HTTP client via StreamingResponse.

    Yields:
        '{"stage": "retrieving"}\\n'
        '{"stage": "reranking"}\\n'
        '{"stage": "generating"}\\n'
        '{"stage": "done", "answer": ..., "sources": [...], ...}\\n'
        # or on failure:
        '{"stage": "error", "detail": "..."}\\n'
    """
    request_id = uuid.uuid4().hex[:12]
    _t_request_start = time.perf_counter()
    baseline_logger.info(
        "request_id=%s request_start wall_timestamp=%s",
        request_id,
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    print(f"[TIMING] request_received: 0.000s  (wall-clock reference)")
    try:
        # ── Stage 1: Retrieve ─────────────────────────────────────────────────
        baseline_logger.info("request_id=%s stage=retrieving start", request_id)
        yield json.dumps({"stage": "retrieving"}) + "\n"

        # Retrieve a wider candidate pool than the final k so the reranker
        # has a real set to discriminate over (same logic as answer_query).
        _t0 = time.perf_counter()
        retrieved = hybrid_retrieve(query, top_k=RERANK_TOP_N, session_id=session_id)
        _t_retrieve = time.perf_counter() - _t0
        baseline_logger.info(
            "request_id=%s stage=retrieving complete duration_ms=%.3f",
            request_id,
            _t_retrieve * 1000,
        )
        print(f"[TIMING] retrieve_total: {_t_retrieve:.3f}s  ({len(retrieved)} candidates)")

    except Exception as exc:
        baseline_logger.info(
            "request_id=%s stage=retrieving error elapsed_ms=%.3f error=%s",
            request_id,
            (time.perf_counter() - _t_request_start) * 1000,
            exc,
        )
        print(f"[TIMING] retrieve_total: ERROR after {time.perf_counter() - _t_request_start:.3f}s — {exc}")
        yield json.dumps({"stage": "error", "detail": str(exc)}) + "\n"
        return

    try:
        # ── Stage 2: Rerank ─────────────────────────────────────────────────
        baseline_logger.info("request_id=%s stage=reranking start", request_id)
        yield json.dumps({"stage": "reranking"}) + "\n"

        _t0 = time.perf_counter()
        reranked = rerank(query, retrieved, top_k=k, text_key="chunk_text")
        _t_rerank = time.perf_counter() - _t0
        baseline_logger.info(
            "request_id=%s stage=reranking complete duration_ms=%.3f",
            request_id,
            _t_rerank * 1000,
        )
        print(f"[TIMING] rerank_total: {_t_rerank:.3f}s  ({len(reranked)} kept from {len(retrieved)})")

    except Exception as exc:
        baseline_logger.info(
            "request_id=%s stage=reranking error elapsed_ms=%.3f error=%s",
            request_id,
            (time.perf_counter() - _t_request_start) * 1000,
            exc,
        )
        print(f"[TIMING] rerank_total: ERROR after {time.perf_counter() - _t_request_start:.3f}s — {exc}")
        yield json.dumps({"stage": "error", "detail": str(exc)}) + "\n"
        return

    # Build chunk objects for prompt construction (mirrors answer_query exactly)
    chunks = [
        RetrievedChunk(
            chunk_id=r["chunk_id"],
            doc_title=r["doc_title"],
            heading=r.get("heading"),
            filepath=r["filepath"],
            content=r["chunk_text"],
            score=r.get("rerank_score", r.get("rrf_score")),
        )
        for r in reranked
    ]

    if not chunks:
        # No relevant content — emit done with the standard refusal payload
        _t_total = time.perf_counter() - _t_request_start
        print(f"[TIMING] prompt_build: 0.000s  (skipped — no chunks after rerank)")
        print(f"[TIMING] generate_total: 0.000s  (skipped — refusal returned)")
        print(f"[TIMING] request_total: {_t_total:.3f}s")
        baseline_logger.info(
            "request_id=%s stage=done complete duration_ms=%.3f refusal=true",
            request_id,
            _t_total * 1000,
        )
        yield json.dumps({
            "stage": "done",
            "answer": "I don't have enough information in the provided documentation to answer this.",
            "sources": [],
            "error": None,
            "generation_backend": None,
        }) + "\n"
        return

    _t0 = time.perf_counter()
    prompt = build_prompt(query, chunks)
    _t_prompt = time.perf_counter() - _t0
    print(f"[TIMING] prompt_build: {_t_prompt:.4f}s  ({len(chunks)} chunks, prompt_len={len(prompt)} chars)")

    try:
        # ── Stage 3: Generate ─────────────────────────────────────────────────
        baseline_logger.info("request_id=%s stage=generating start", request_id)
        yield json.dumps({"stage": "generating"}) + "\n"

        _t0 = time.perf_counter()
        answer, backend = generate(prompt, system=SYSTEM_PROMPT, query_summary=query)
        _t_generate = time.perf_counter() - _t0
        baseline_logger.info(
            "request_id=%s stage=generating complete duration_ms=%.3f",
            request_id,
            _t_generate * 1000,
        )
        print(f"[TIMING] generate_total: {_t_generate:.3f}s  (backend={backend})")

    except Exception as exc:
        baseline_logger.info(
            "request_id=%s stage=generating error elapsed_ms=%.3f error=%s",
            request_id,
            (time.perf_counter() - _t_request_start) * 1000,
            exc,
        )
        print(f"[TIMING] generate_total: ERROR after {time.perf_counter() - _t_request_start:.3f}s — {exc}")
        yield json.dumps({"stage": "error", "detail": str(exc)}) + "\n"
        return

    sources = [
        {
            "index":        i + 1,
            "doc_title":    c.doc_title,
            "filepath":     c.filepath,
            "heading":      c.heading,
            "content":      c.content,
            "rerank_score": r.get("rerank_score"),   # real score; None when reranker was skipped
            "source_url":   r.get("source_url"),
            "external_id":  r.get("external_id"),    # corpus-level ID (e.g. SciFact CorpusId); None otherwise
        }
        for i, (c, r) in enumerate(zip(chunks, reranked))
    ]

    # ── Stage 4: Done ───────────────────────────────────────────────────────
    _t_total = time.perf_counter() - _t_request_start
    baseline_logger.info(
        "request_id=%s stage=done complete duration_ms=%.3f refusal=false",
        request_id,
        _t_total * 1000,
    )
    print(f"[TIMING] request_total: {_t_total:.3f}s")
    yield json.dumps({
        "stage": "done",
        "answer": answer,
        "sources": sources,
        "error": None,
        "generation_backend": backend,
    }) + "\n"
