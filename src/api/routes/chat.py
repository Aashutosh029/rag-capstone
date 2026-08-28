from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.auth.dependencies import get_current_user
from src.generate.rag_service_stream import answer_query_stream

router = APIRouter()


class QueryRequest(BaseModel):
    query: str
    k: int = 5
    session_id: str | None = None


# QueryResponse is kept here for documentation / OpenAPI schema reference.
# The live endpoint now streams NDJSON instead of returning a single JSON blob.
# Each line is one of:
#   {"stage": "retrieving"}
#   {"stage": "reranking"}
#   {"stage": "generating"}
#   {"stage": "done", "answer": "...", "sources": [...], "error": null, "generation_backend": "groq"}
#   {"stage": "error", "detail": "..."}
class QueryResponse(BaseModel):
    answer: str | None
    sources: list[dict]
    error: str | None = None
    generation_backend: str | None = None


@router.post("/query", response_class=StreamingResponse)
def query_endpoint(req: QueryRequest, current_user: str = Depends(get_current_user)):
    """
    Run the RAG pipeline (retrieve → rerank → generate) and stream stage
    transitions as newline-delimited JSON (NDJSON).

    The request schema is unchanged. Auth (JWT bearer) is unchanged.
    Only the response transport has changed: streaming NDJSON instead of
    a single JSON blob.
    """
    return StreamingResponse(
        answer_query_stream(req.query, k=req.k, session_id=req.session_id),
        media_type="application/x-ndjson",
    )
