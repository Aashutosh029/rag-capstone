"""
One-time script to create the single user for this system.

Usage:
    python scripts/seed_user.py <username>
    (will prompt for password securely, without echoing it to the terminal)
"""

import sys
from getpass import getpass

import psycopg2

from src.auth.config import DB_DSN
from src.auth.security import hash_password


def seed_user(username: str, password: str) -> None:
    hashed = hash_password(password)
    conn = psycopg2.connect(DB_DSN)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO users (username, hashed_password) VALUES (%s, %s) "
                "ON CONFLICT (username) DO UPDATE SET hashed_password = EXCLUDED.hashed_password",
                (username, hashed),
            )
        conn.commit()
        print(f"User '{username}' created/updated successfully.")
    finally:
        conn.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/seed_user.py <username>")
        sys.exit(1)

    username = sys.argv[1]
    password = getpass("Enter password: ")
    confirm = getpass("Confirm password: ")

    if password != confirm:
        print("Passwords do not match.")
        sys.exit(1)

    seed_user(username, password)
