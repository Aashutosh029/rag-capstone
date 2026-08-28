"""
POST /auth/login — issues a JWT on successful username/password auth.
"""

import psycopg2
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

from src.auth.config import DB_DSN
from src.auth.security import create_access_token, verify_password

router = APIRouter()


@router.post("/auth/login")
def login(form_data: OAuth2PasswordRequestForm = Depends()) -> dict:
    conn = psycopg2.connect(DB_DSN)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT hashed_password FROM users WHERE username = %s",
                (form_data.username,),
            )
            row = cur.fetchone()
    finally:
        conn.close()

    if row is None or not verify_password(form_data.password, row[0]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
        )

    token = create_access_token(username=form_data.username)
    return {"access_token": token, "token_type": "bearer"}
