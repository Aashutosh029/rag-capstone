from fastapi import APIRouter, Depends
from pydantic import BaseModel

from src.auth.dependencies import get_current_user
from src.ingest.url_ingest import ingest_urls
from src.retrieve.hybrid_retriever import get_connection

router = APIRouter()


class IngestRequest(BaseModel):
    urls: list[str]
    session_id: str


class IngestResponse(BaseModel):
    ingested: list[dict]
    failed: list[dict]
    total_chunks: int = 0


@router.post("/ingest", response_model=IngestResponse)
def ingest_endpoint(req: IngestRequest, current_user: str = Depends(get_current_user)):
    user_id = None
    if current_user:
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM users WHERE username = %s;", (current_user,))
                row = cur.fetchone()
                if row:
                    user_id = row[0]
        finally:
            conn.close()

    result = ingest_urls(req.urls, session_id=req.session_id, user_id=user_id)
    total_chunks = sum(item.get("n_chunks", 0) for item in result.get("ingested", []))
    return IngestResponse(
        ingested=result.get("ingested", []),
        failed=result.get("failed", []),
        total_chunks=total_chunks,
    )
