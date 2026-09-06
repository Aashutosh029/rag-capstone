from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, field_validator

from src.auth.dependencies import get_current_user
from src.ingest.url_ingest import ingest_urls
from src.retrieve.hybrid_retriever import get_connection

router = APIRouter()


class IngestRequest(BaseModel):
    urls: list[str]
    session_id: str

    @field_validator("urls")
    @classmethod
    def validate_urls(cls, v: list[str]) -> list[str]:
        cleaned = [u.strip() for u in v if isinstance(u, str) and u.strip()]
        if not cleaned:
            raise ValueError("At least one valid URL must be provided.")
        if len(cleaned) > 3:
            raise ValueError("Maximum 3 URLs allowed per ingestion request.")
        return cleaned


class IngestResponse(BaseModel):
    ingested: list[dict]
    failed: list[dict]
    total_chunks: int = 0


@router.post("/ingest", response_model=IngestResponse)
def ingest_endpoint(req: IngestRequest, current_user: str = Depends(get_current_user)):
    if len(req.urls) > 3:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 3 URLs allowed per ingestion request.",
        )
    if not req.urls:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one URL must be provided.",
        )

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
