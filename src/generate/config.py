import os
from enum import Enum
from dotenv import load_dotenv

load_dotenv()


# -----------------------------------------------------------------------------
# Generation Backend Selection
# -----------------------------------------------------------------------------
# Options: "groq" (default), "local" (Ollama Phi-3 Mini), "auto" (Groq with Ollama fallback on 429)
GENERATION_BACKEND = os.getenv("GENERATION_BACKEND", "groq").strip().lower()

# Local Ollama Generation Settings (Phi-3 Mini by default)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LOCAL_MODEL = os.getenv("LOCAL_MODEL", "phi3")
LOCAL_TIMEOUT_SECONDS = int(os.getenv("LOCAL_TIMEOUT_SECONDS", "300"))


# -----------------------------------------------------------------------------
# Legacy Ollama Multi-model config (kept for backward compatibility)
# -----------------------------------------------------------------------------
class OllamaMode(str, Enum):
    DEV = "dev"
    DEMO = "demo"


MODEL_MAP = {
    OllamaMode.DEV: "qwen2.5:3b-instruct",
    OllamaMode.DEMO: "llama3.1:8b",
}

OLLAMA_ACTIVE_MODE = OllamaMode(os.getenv("OLLAMA_ACTIVE_MODE", "dev"))
ACTIVE_MODEL = MODEL_MAP[OLLAMA_ACTIVE_MODE]

TIMEOUT_SECONDS = {
    OllamaMode.DEV: 120,
    OllamaMode.DEMO: 180,
}[OLLAMA_ACTIVE_MODE]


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

