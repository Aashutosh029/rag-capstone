"""
Configuration for JWT authentication (Phase 4).
"""

import os
from dotenv import load_dotenv

load_dotenv()

DB_DSN = os.environ.get("DATABASE_URL", "postgresql://rag:devpass@localhost:5433/rag_capstone")

# IMPORTANT: JWT_SECRET_KEY has no safe default. Generate one with:
#   python -c "import secrets; print(secrets.token_hex(32))"
# and set it in your .env file. The app should fail loudly if it's unset,
# rather than silently signing tokens with a guessable default.
JWT_SECRET_KEY = os.environ["JWT_SECRET_KEY"]

JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))
