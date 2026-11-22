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


# ---------------------------------------------------------------------------
# List sessions
# ---------------------------------------------------------------------------

class SessionSummary(BaseModel):
    session_id: str
    chunk_count: int
    title: str
    filepath: str | None = None
    source_urls: list[str] = []
    is_protected: bool = False


class ListSessionsResponse(BaseModel):
    sessions: list[SessionSummary]


@router.get("/sessions", response_model=ListSessionsResponse)
def list_sessions(current_user: str = Depends(get_current_user)):
    protected_ids = list(get_protected_session_ids())
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            # Resolve user_id from current_user
            cur.execute("SELECT id FROM users WHERE username = %s;", (current_user,))
            urow = cur.fetchone()
            user_id = urow[0] if urow else -1

            cur.execute("""
                SELECT session_id, COUNT(*) AS chunk_count,
                       MIN(doc_title) AS sample_title, MIN(filepath) AS sample_filepath,
                       array_agg(DISTINCT source_url) FILTER (WHERE source_url IS NOT NULL) AS source_urls,
                       array_agg(DISTINCT doc_title) FILTER (WHERE doc_title IS NOT NULL) AS doc_titles
                FROM chunks
                WHERE session_id IS NOT NULL
                  AND (session_id::text = ANY(%s) OR user_id = %s)
                GROUP BY session_id
                ORDER BY MIN(id) ASC;
            """, (protected_ids, user_id))
            rows = cur.fetchall()
    finally:
        conn.close()

    sessions = []
    for sid_raw, count, title, fpath, surls, doc_titles in rows:
        sid = str(sid_raw)
        if doc_titles and len(doc_titles) > 1:
            display = ", ".join(doc_titles[:3])
        else:
            display = title or fpath or f"Session {sid[:8]}"
        sessions.append(
            SessionSummary(
                session_id=sid,
                chunk_count=count,
                title=display,
                filepath=fpath,
                source_urls=surls or [],
                is_protected=(sid in protected_ids),
            )
        )
    return ListSessionsResponse(sessions=sessions)


# ---------------------------------------------------------------------------
# Ephemeral session cleanup (DELETE /sessions/cleanup)
# ---------------------------------------------------------------------------

class CleanupSessionsResponse(BaseModel):
    status: str
    sessions_deleted: int
    chunks_deleted: int


@router.delete("/sessions/cleanup", response_model=CleanupSessionsResponse)
def cleanup_ephemeral_sessions(current_user: str = Depends(get_current_user)):
    """
    Purge all custom/ephemeral session chunks and orphaned documents for the current user.
    Protected grounding paper sessions are never touched.
    """
    protected_ids = list(get_protected_session_ids())
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM users WHERE username = %s;", (current_user,))
            urow = cur.fetchone()
            if not urow:
                return CleanupSessionsResponse(status="ok", sessions_deleted=0, chunks_deleted=0)
            user_id = urow[0]

            cur.execute(
                """
                WITH deleted_chunks AS (
                    DELETE FROM chunks
                    WHERE user_id = %s
                      AND (session_id IS NULL OR NOT (session_id::text = ANY(%s)))
                    RETURNING session_id, document_id
                )
                SELECT COUNT(DISTINCT session_id), COUNT(*), array_agg(DISTINCT document_id)
                FROM deleted_chunks;
                """,
                (user_id, protected_ids),
            )
            row = cur.fetchone()
            sessions_deleted = row[0] if row and row[0] else 0
            chunks_deleted = row[1] if row and row[1] else 0
            doc_ids = row[2] if row and row[2] else []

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
        raise HTTPException(status_code=500, detail=f"Cleanup failed: {e}")
    finally:
        conn.close()

    return CleanupSessionsResponse(
        status="cleaned",
        sessions_deleted=sessions_deleted,
        chunks_deleted=chunks_deleted,
    )


# ---------------------------------------------------------------------------
# Whole-session delete
# ---------------------------------------------------------------------------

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
            cur.execute("SELECT id FROM users WHERE username = %s;", (current_user,))
            urow = cur.fetchone()
            user_id = urow[0] if urow else -1

            # Only admin or the creator can delete their session
            if current_user == "admin":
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
            else:
                cur.execute(
                    """
                    WITH deleted_chunks AS (
                        DELETE FROM chunks 
                        WHERE session_id = %s AND user_id = %s
                        RETURNING id, document_id
                    )
                    SELECT COUNT(*), array_agg(DISTINCT document_id) 
                    FROM deleted_chunks;
                    """,
                    (sid, user_id),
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


# ---------------------------------------------------------------------------
# Per-source-URL delete  (DELETE /sessions/{session_id}/sources)
# ---------------------------------------------------------------------------

class DeleteSourceRequest(BaseModel):
    source_url: str


class DeleteSourceResponse(BaseModel):
    status: str
    session_id: str
    source_url: str
    chunks_deleted: int


@router.delete(
    "/sessions/{session_id}/sources",
    response_model=DeleteSourceResponse,
    summary="Remove a single ingested source URL from a session",
    description=(
        "Deletes all chunks that belong to both `session_id` and `source_url`. "
        "If the underlying document row has no remaining chunks after this removal "
        "it is also deleted (same orphan-cleanup logic as whole-session delete). "
        "Protected grounding-paper sessions are blocked."
    ),
)
def delete_source(
    session_id: str,
    req: DeleteSourceRequest,
    current_user: str = Depends(get_current_user),
):
    sid = session_id.strip()
    src = req.source_url.strip()

    if not sid:
        raise HTTPException(status_code=400, detail="session_id cannot be empty")
    if not src:
        raise HTTPException(status_code=400, detail="source_url cannot be empty")

    protected_ids = get_protected_session_ids()
    if sid in protected_ids:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot modify protected grounding paper sessions.",
        )

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM users WHERE username = %s;", (current_user,))
            urow = cur.fetchone()
            if not urow:
                raise HTTPException(status_code=404, detail="User not found")
            user_id = urow[0]

            # Delete matching chunks and collect affected document IDs
            cur.execute(
                """
                WITH deleted_chunks AS (
                    DELETE FROM chunks
                    WHERE session_id = %s
                      AND source_url  = %s
                      AND user_id = %s
                    RETURNING id, document_id
                )
                SELECT COUNT(*), array_agg(DISTINCT document_id)
                FROM deleted_chunks;
                """,
                (sid, src, user_id),
            )
            row = cur.fetchone()
            chunks_deleted = row[0] if row else 0
            doc_ids = row[1] if row and row[1] else []

            # Orphan-cleanup: remove document rows that now have no chunks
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
        raise HTTPException(
            status_code=404,
            detail="No chunks found for this session_id + source_url combination.",
        )

    return DeleteSourceResponse(
        status="deleted",
        session_id=sid,
        source_url=src,
        chunks_deleted=chunks_deleted,
    )
