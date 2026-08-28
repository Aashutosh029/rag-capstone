import json
import os
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from src.auth.dependencies import get_current_user
from src.retrieve.hybrid_retriever import get_connection

router = APIRouter()

SESSION_MAP_PATH = "eval/session_map.json"


def get_protected_session_ids() -> set[str]:
    if os.path.exists(SESSION_MAP_PATH):
        try:
            with open(SESSION_MAP_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                return set(meta["session_id"] for meta in data.values())
        except Exception:
            return set()
    return set()


class DeleteSessionResponse(BaseModel):
    status: str
    session_id: str
    chunks_deleted: int


@router.delete("/sessions/{session_id}", response_model=DeleteSessionResponse)
def delete_session(session_id: str, current_user: str = Depends(get_current_user)):
    sid = session_id.strip()
    if not sid:
        raise HTTPException(status_code=400, detail="session_id cannot be empty")

    protected_ids = get_protected_session_ids()
    if sid in protected_ids:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot delete protected grounding paper sessions.",
        )

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH deleted_chunks AS (
                    DELETE FROM chunks 
                    WHERE session_id = %s 
                    RETURNING id, document_id
                )
                SELECT COUNT(*), array_agg(DISTINCT document_id) 
                FROM deleted_chunks;
                """,
                (sid,),
            )
            row = cur.fetchone()
            chunks_deleted = row[0] if row else 0
            doc_ids = row[1] if row and row[1] else []

            if doc_ids:
                cur.execute(
                    """
                    DELETE FROM documents
                    WHERE id = ANY(%s)
                      AND NOT EXISTS (
                          SELECT 1 FROM chunks WHERE chunks.document_id = documents.id
                      );
                    """,
                    (doc_ids,),
                )

        conn.commit()
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=f"Database deletion failed: {e}")
    finally:
        conn.close()

    if chunks_deleted == 0:
        raise HTTPException(status_code=404, detail="Session not found or already deleted.")

    return DeleteSessionResponse(
        status="deleted",
        session_id=sid,
        chunks_deleted=chunks_deleted,
    )
