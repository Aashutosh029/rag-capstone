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
from collections.abc import Generator

from src.generate.generator import generate
from src.generate.prompt_builder import SYSTEM_PROMPT, RetrievedChunk, build_prompt
from src.rerank.config import RERANK_TOP_N
from src.rerank.reranker import rerank
from src.retrieve.hybrid_retriever import hybrid_retrieve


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
    try:
        # ── Stage 1: Retrieve ──────────────────────────────────────────────
        yield json.dumps({"stage": "retrieving"}) + "\n"

        # Retrieve a wider candidate pool than the final k so the reranker
        # has a real set to discriminate over (same logic as answer_query).
        retrieved = hybrid_retrieve(query, top_k=RERANK_TOP_N, session_id=session_id)

    except Exception as exc:
        yield json.dumps({"stage": "error", "detail": str(exc)}) + "\n"
        return

    try:
        # ── Stage 2: Rerank ────────────────────────────────────────────────
        yield json.dumps({"stage": "reranking"}) + "\n"

        reranked = rerank(query, retrieved, top_k=k, text_key="chunk_text")

    except Exception as exc:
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
        yield json.dumps({
            "stage": "done",
            "answer": "I don't have enough information in the provided documentation to answer this.",
            "sources": [],
            "error": None,
            "generation_backend": None,
        }) + "\n"
        return

    prompt = build_prompt(query, chunks)

    try:
        # ── Stage 3: Generate ──────────────────────────────────────────────
        yield json.dumps({"stage": "generating"}) + "\n"

        answer, backend = generate(prompt, system=SYSTEM_PROMPT, query_summary=query)

    except Exception as exc:
        yield json.dumps({"stage": "error", "detail": str(exc)}) + "\n"
        return

    sources = [
        {
            "index": i + 1,
            "doc_title": c.doc_title,
            "filepath": c.filepath,
            "heading": c.heading,
            "content": c.content,
        }
        for i, c in enumerate(chunks)
    ]

    # ── Stage 4: Done ──────────────────────────────────────────────────────
    yield json.dumps({
        "stage": "done",
        "answer": answer,
        "sources": sources,
        "error": None,
        "generation_backend": backend,
    }) + "\n"
