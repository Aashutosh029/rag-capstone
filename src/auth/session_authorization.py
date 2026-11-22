import json
import os
import uuid

from fastapi import HTTPException, status

from src.retrieve.hybrid_retriever import get_connection

SESSION_MAP_PATH = "eval/session_map.json"


def parse_session_id(session_id: str | None) -> str | None:
    if not session_id:
        return None
    try:
        return str(uuid.UUID(str(session_id).strip()))
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="session_id must be a valid UUID",
        )


def get_protected_session_ids() -> set[str]:
    if not os.path.exists(SESSION_MAP_PATH):
        return set()
    try:
        with open(SESSION_MAP_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            str(meta["session_id"])
            for meta in data.values()
            if isinstance(meta, dict) and meta.get("session_id")
        }
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return set()


def resolve_user_id(username: str, conn) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM users WHERE username = %s;", (username,))
        row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return int(row[0])


def ensure_session_access(
    username: str,
    session_id: str | None,
    *,
    allow_create: bool = False,
    conn=None,
) -> int | None:
    if not session_id:
        return None

    normalized = parse_session_id(session_id)
    if normalized in get_protected_session_ids():
        if allow_create:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cannot modify protected grounding paper sessions.",
            )
        return None

    own_conn = conn is None
    db = conn or get_connection()
    try:
        user_id = resolve_user_id(username, db)
        with db.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT user_id FROM chunks WHERE session_id = %s;",
                (normalized,),
            )
            owners = [row[0] for row in cur.fetchall()]

        if owners and (any(owner is None for owner in owners) or any(int(owner) != user_id for owner in owners)):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Session not found",
            )
        if not owners and not allow_create:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Session not found",
            )
        return user_id
    finally:
        if own_conn:
            db.close()
