"""
Authentication routes:
- POST /auth/register — registers a new user with username, email, password, full_name.
- POST /auth/login — issues a JWT on successful username/email + password auth.
- GET /auth/me — returns current authenticated user profile.
- POST /auth/change-password — changes user password after verifying current password.
- DELETE /auth/account — deletes user account after password verification (admin protected).
"""

import re
from datetime import datetime
import psycopg2
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel

from src.auth.config import DB_DSN
from src.auth.dependencies import get_current_user
from src.auth.security import create_access_token, hash_password, verify_password

router = APIRouter()

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str
    full_name: str | None = None
    security_question: str
    security_answer: str


class RegisterResponse(BaseModel):
    username: str
    email: str


class UserProfileResponse(BaseModel):
    username: str
    email: str | None = None
    full_name: str | None = None
    created_at: datetime


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


class DeleteAccountRequest(BaseModel):
    password: str


class SecurityQuestionResponse(BaseModel):
    question: str


class ResetPasswordRequest(BaseModel):
    identifier: str
    security_answer: str
    new_password: str


@router.post(
    "/auth/register",
    status_code=status.HTTP_201_CREATED,
    response_model=RegisterResponse,
    summary="Register a new user",
)
def register(req: RegisterRequest) -> RegisterResponse:
    username = req.username.strip()
    email = req.email.strip().lower()
    password = req.password
    security_question = req.security_question.strip()
    security_answer = req.security_answer.strip().lower()

    if not username:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username cannot be empty",
        )

    if not email or not EMAIL_REGEX.match(email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid email format",
        )

    if len(password) < 8:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password must be at least 8 characters long",
        )

    if not security_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Security question cannot be empty",
        )

    if not security_answer:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Security answer cannot be empty",
        )

    conn = psycopg2.connect(DB_DSN)
    try:
        with conn.cursor() as cur:
            # Check for existing username or email
            cur.execute(
                "SELECT username, email FROM users WHERE username = %s OR email = %s",
                (username, email),
            )
            existing = cur.fetchall()
            for existing_username, existing_email in existing:
                if existing_username == username:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail="Username is already taken",
                    )
                if existing_email == email:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail="Email is already registered",
                    )

            hashed = hash_password(password)
            sec_ans_hash = hash_password(security_answer)
            cur.execute(
                """
                INSERT INTO users (username, email, hashed_password, full_name, security_question, security_answer_hash)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING username, email;
                """,
                (username, email, hashed, req.full_name.strip() if req.full_name else None, security_question, sec_ans_hash),
            )
            row = cur.fetchone()
            conn.commit()
    except psycopg2.IntegrityError:
        conn.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Username or email already exists",
        )
    finally:
        conn.close()

    return RegisterResponse(username=row[0], email=row[1])


@router.get(
    "/auth/security-question",
    response_model=SecurityQuestionResponse,
    summary="Get security question for password reset",
)
def get_security_question(identifier: str) -> SecurityQuestionResponse:
    ident = identifier.strip()
    if not ident:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No security question set for this account. Contact your administrator.",
        )

    conn = psycopg2.connect(DB_DSN)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT security_question FROM users WHERE username = %s OR email = %s",
                (ident, ident.lower()),
            )
            row = cur.fetchone()
    finally:
        conn.close()

    if row is None or row[0] is None or not row[0].strip():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No security question set for this account. Contact your administrator.",
        )

    return SecurityQuestionResponse(question=row[0])


@router.post(
    "/auth/reset-password",
    summary="Reset password using security question verification",
)
def reset_password(req: ResetPasswordRequest) -> dict:
    ident = req.identifier.strip()
    ans = req.security_answer.strip().lower()

    if len(req.new_password) < 8:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password must be at least 8 characters long",
        )

    conn = psycopg2.connect(DB_DSN)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT username, security_answer_hash FROM users WHERE username = %s OR email = %s",
                (ident, ident.lower()),
            )
            row = cur.fetchone()

            if row is None or row[1] is None or not verify_password(ans, row[1]):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Incorrect answer or account not found",
                )

            canonical_username = row[0]
            new_hash = hash_password(req.new_password)
            cur.execute(
                "UPDATE users SET hashed_password = %s WHERE username = %s",
                (new_hash, canonical_username),
            )
        conn.commit()
    finally:
        conn.close()

    return {"detail": "Password reset successfully"}


@router.post("/auth/login")
def login(form_data: OAuth2PasswordRequestForm = Depends()) -> dict:
    login_id = form_data.username.strip()
    conn = psycopg2.connect(DB_DSN)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT username, hashed_password FROM users WHERE username = %s OR email = %s",
                (login_id, login_id.lower()),
            )
            row = cur.fetchone()
    finally:
        conn.close()

    if row is None or not verify_password(form_data.password, row[1]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
        )

    canonical_username = row[0]
    token = create_access_token(username=canonical_username)
    return {"access_token": token, "token_type": "bearer"}


@router.get(
    "/auth/me",
    response_model=UserProfileResponse,
    summary="Get current user profile",
)
def get_me(current_user: str = Depends(get_current_user)) -> UserProfileResponse:
    conn = psycopg2.connect(DB_DSN)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT username, email, full_name, created_at FROM users WHERE username = %s",
                (current_user,),
            )
            row = cur.fetchone()
    finally:
        conn.close()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    return UserProfileResponse(
        username=row[0],
        email=row[1],
        full_name=row[2],
        created_at=row[3],
    )


@router.post(
    "/auth/change-password",
    summary="Change current user password",
)
def change_password(
    req: ChangePasswordRequest,
    current_user: str = Depends(get_current_user),
) -> dict:
    if len(req.new_password) < 8:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password must be at least 8 characters long",
        )

    conn = psycopg2.connect(DB_DSN)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT hashed_password FROM users WHERE username = %s",
                (current_user,),
            )
            row = cur.fetchone()
            if row is None or not verify_password(req.current_password, row[0]):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Current password is incorrect",
                )

            new_hash = hash_password(req.new_password)
            cur.execute(
                "UPDATE users SET hashed_password = %s WHERE username = %s",
                (new_hash, current_user),
            )
        conn.commit()
    finally:
        conn.close()

    return {"detail": "Password updated successfully"}


@router.delete(
    "/auth/account",
    summary="Delete current user account",
)
def delete_account(
    req: DeleteAccountRequest,
    current_user: str = Depends(get_current_user),
) -> dict:
    if current_user == "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot delete the admin account",
        )

    conn = psycopg2.connect(DB_DSN)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT hashed_password FROM users WHERE username = %s",
                (current_user,),
            )
            row = cur.fetchone()
            if row is None or not verify_password(req.password, row[0]):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Incorrect password",
                )

            cur.execute("DELETE FROM users WHERE username = %s", (current_user,))
        conn.commit()
    finally:
        conn.close()

    return {"detail": "Account deleted"}
