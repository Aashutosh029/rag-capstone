"""
Phase 2: FastAPI endpoint wrapping the hybrid retrieval pipeline.

Run: uvicorn src.api.main:app --reload
Then test: http://127.0.0.1:8000/docs (interactive Swagger UI)
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.retrieve.hybrid_retriever import get_connection, get_model, hybrid_retrieve
from src.api.routes.chat import router as chat_router
from src.api.routes.auth import router as auth_router
from src.api.routes.ingest import router as ingest_router
from src.api.routes.sessions import router as sessions_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Preload BGE-M3 once at startup so the first real request isn't slow.
    # Model loads into the module-level singleton in hybrid_retriever.
    print("Preloading BGE-M3 model...")
    get_model()
    print("Model loaded. API ready.")
    yield
    # No explicit teardown needed — psycopg2 connections are opened
    # per-request and closed within hybrid_retrieve().


app = FastAPI(title="FastAPI Docs RAG — Retrieval API", lifespan=lifespan)
app.include_router(chat_router)
app.include_router(auth_router)
app.include_router(ingest_router)
app.include_router(sessions_router)


class SearchResult(BaseModel):
    chunk_id: int
    rrf_score: float
    chunk_text: str
    doc_title: str
    filepath: str
    heading: str | None
    category: str | None


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., min_length=1, description="Search query"),
    top_k: int = Query(5, ge=1, le=20, description="Number of results to return"),
    session_id: str | None = Query(None, description="Optional session UUID for isolated retrieval"),
):
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    conn = get_connection()
    try:
        results = hybrid_retrieve(q, top_k=top_k, session_id=session_id, conn=conn)
    finally:
        conn.close()

    return {"query": q, "results": results}