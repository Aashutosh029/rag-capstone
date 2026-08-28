from src.generate.generator import generate
from src.generate.prompt_builder import SYSTEM_PROMPT, RetrievedChunk, build_prompt
from src.rerank.config import RERANK_TOP_N
from src.rerank.reranker import rerank
from src.retrieve.hybrid_retriever import hybrid_retrieve


def answer_query(query: str, k: int = 5, session_id: str | None = None) -> dict:
    # Retrieve a wider candidate pool (RERANK_TOP_N) than the final k we
    # actually need — reranking then narrows it back down to k, so the
    # cross-encoder gets a real set to discriminate over instead of
    # re-scoring an already-tiny RRF top-k.
    # session_id=None → base corpus; session_id=<uuid> → that session only.
    # Reranking is always applied regardless of corpus source (RERANK_ENABLED
    # env var is the escape hatch if needed).
    retrieved = hybrid_retrieve(query, top_k=RERANK_TOP_N, session_id=session_id)

    reranked = rerank(query, retrieved, top_k=k, text_key="chunk_text")

    chunks = [
        RetrievedChunk(
            chunk_id=r["chunk_id"],
            doc_title=r["doc_title"],
            heading=r.get("heading"),
            filepath=r["filepath"],
            content=r["chunk_text"],
            # rerank_score when reranking ran; falls back to rrf_score if
            # RERANK_ENABLED=False caused rerank() to pass candidates through
            # unscored.
            score=r.get("rerank_score", r.get("rrf_score")),
        )
        for r in reranked
    ]

    if not chunks:
        return {
            "error": None,
            "answer": "I don't have enough information in the provided documentation to answer this.",
            "sources": [],
            "generation_backend": None,
        }

    prompt = build_prompt(query, chunks)

    try:
        answer, backend = generate(prompt, system=SYSTEM_PROMPT, query_summary=query)
    except Exception as e:
        return {
            "error": str(e),
            "answer": None,
            "sources": [],
            "generation_backend": None,
        }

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

    return {
        "error": None,
        "answer": answer,
        "sources": sources,
        "generation_backend": backend,
    }
