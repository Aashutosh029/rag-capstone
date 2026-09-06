import json
import os
import uuid
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.auth.dependencies import get_current_user
from src.generate.rag_service_stream import answer_query_stream
from src.retrieve.hybrid_retriever import get_connection

router = APIRouter()

SESSION_MAP_PATH = "eval/session_map.json"


def parse_valid_uuid(session_id: str | None) -> str | None:
    if not session_id:
        return None
    try:
        return str(uuid.UUID(str(session_id).strip()))
    except (ValueError, AttributeError):
        return None


def resolve_session_meta(session_id: str | None, conn) -> tuple[str | None, str | None]:
    if not session_id:
        return ("Base Corpus", None)

    sid_str = str(session_id).strip()

    # 1. Check eval/session_map.json (grounding papers)
    if os.path.exists(SESSION_MAP_PATH):
        try:
            with open(SESSION_MAP_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                for cite_key, meta in data.items():
                    if meta.get("session_id") == sid_str:
                        return (meta.get("title") or cite_key, meta.get("source_url"))
        except Exception:
            pass

    # 2. Check chunks table in Postgres (custom uploaded docs)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT array_agg(DISTINCT COALESCE(doc_title, page_title, filepath)) FILTER (WHERE COALESCE(doc_title, page_title, filepath) IS NOT NULL),
                       array_agg(DISTINCT source_url) FILTER (WHERE source_url IS NOT NULL)
                FROM chunks
                WHERE session_id = %s
                """,
                (sid_str,),
            )
            row = cur.fetchone()
            if row and (row[0] or row[1]):
                titles = row[0] or []
                surls = row[1] or []
                title_str = ", ".join(titles[:3]) if titles else f"Session {sid_str[:8]}"
                surl_str = ", ".join(surls) if surls else None
                return (title_str, surl_str)
    except Exception:
        pass

    return (f"Session {sid_str[:8]}", None)


def log_chat_history(
    username: str,
    session_id: str | None,
    query: str,
    answer: str,
):
    try:
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                # 1. Resolve user_id
                cur.execute("SELECT id FROM users WHERE username = %s", (username,))
                user_row = cur.fetchone()
                if not user_row:
                    return
                user_id = user_row[0]

                # 2. Resolve session label & source URL
                session_label, source_url = resolve_session_meta(session_id, conn)
                valid_uuid = parse_valid_uuid(session_id)

                # 3. Insert history record
                cur.execute(
                    """
                    INSERT INTO chat_history (
                        user_id, session_id, session_label, source_url, query, answer
                    ) VALUES (%s, %s, %s, %s, %s, %s);
                    """,
                    (user_id, valid_uuid, session_label, source_url, query, answer),
                )
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        print(f"[CHAT_HISTORY] Logging failed (non-fatal): {exc}", flush=True)


def stream_query_and_log(
    query: str,
    k: int = 5,
    session_id: str | None = None,
    current_user: str = "anonymous",
):
    final_answer = None
    for line in answer_query_stream(query, k=k, session_id=session_id):
        yield line
        try:
            data = json.loads(line)
            stage = data.get("stage")
            if stage == "done":
                final_answer = data.get("answer") or ""
            elif stage == "error":
                final_answer = f"Error: {data.get('detail', 'Unknown error')}"
        except Exception:
            pass

    # Fire-and-forget logging after response is fully generated and streamed
    if final_answer is not None:
        try:
            log_chat_history(
                username=current_user,
                session_id=session_id,
                query=query,
                answer=final_answer,
            )
        except Exception as exc:
            print(f"[CHAT_HISTORY] Stream log error (non-fatal): {exc}", flush=True)


class QueryRequest(BaseModel):
    query: str
    k: int = 5
    session_id: str | None = None


class QueryResponse(BaseModel):
    answer: str | None
    sources: list[dict]
    error: str | None = None
    generation_backend: str | None = None


class ChatHistoryItem(BaseModel):
    id: int
    session_id: str | None = None
    session_label: str | None = None
    source_url: str | None = None
    query: str
    answer: str
    created_at: datetime


class ChatHistoryResponse(BaseModel):
    history: list[ChatHistoryItem]
    total: int
    limit: int
    offset: int


@router.post("/query", response_class=StreamingResponse)
def query_endpoint(req: QueryRequest, current_user: str = Depends(get_current_user)):
    """
    Run the RAG pipeline (retrieve → rerank → generate) and stream stage
    transitions as newline-delimited JSON (NDJSON), then log chat history.
    """
    return StreamingResponse(
        stream_query_and_log(
            req.query,
            k=req.k,
            session_id=req.session_id,
            current_user=current_user,
        ),
        media_type="application/x-ndjson",
    )


@router.get("/history", response_model=ChatHistoryResponse)
def get_history(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    current_user: str = Depends(get_current_user),
):
    """
    Return the authenticated user's chat history ordered by created_at DESC.
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM users WHERE username = %s", (current_user,))
            user_row = cur.fetchone()
            if not user_row:
                raise HTTPException(status_code=404, detail="User not found")
            user_id = user_row[0]

            cur.execute("SELECT COUNT(*) FROM chat_history WHERE user_id = %s", (user_id,))
            total = cur.fetchone()[0]

            cur.execute(
                """
                SELECT id, session_id, session_label, source_url, query, answer, created_at
                FROM chat_history
                WHERE user_id = %s
                ORDER BY created_at DESC
                LIMIT %s OFFSET %s
                """,
                (user_id, limit, offset),
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    items = [
        ChatHistoryItem(
            id=r[0],
            session_id=str(r[1]) if r[1] else None,
            session_label=r[2],
            source_url=r[3],
            query=r[4],
            answer=r[5],
            created_at=r[6],
        )
        for r in rows
    ]
    return ChatHistoryResponse(history=items, total=total, limit=limit, offset=offset)
