import os
from dotenv import load_dotenv

load_dotenv()


# -----------------------------------------------------------------------------
# Groq Cloud API Configuration
# -----------------------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

GROQ_MODEL_MAP = {
    "dev": "openai/gpt-oss-20b",
    "demo": "openai/gpt-oss-120b",
}
GROQ_ACTIVE_MODE = os.getenv("GROQ_ACTIVE_MODE", "dev")
GROQ_ACTIVE_MODEL = GROQ_MODEL_MAP.get(GROQ_ACTIVE_MODE, "openai/gpt-oss-20b")

# Groq is fast (LPU hardware) -- ceiling timeout
GROQ_TIMEOUT_SECONDS = int(os.getenv("GROQ_TIMEOUT_SECONDS", "30"))
