"""
Groq cloud API client for LLM generation (Phase 4 pivot from local Ollama).

Local Ollama inference (llama3.1:8b / qwen2.5:3b-instruct) caused OOM
crashes and ~100-110s/query latency on the CPU-only dev machine. Groq's
LPU hardware serves the same open-source model family (Llama 3.x) with
predictable, fixed rate limits and far lower latency.

Exception class names are kept identical to the previous ollama_client.py
(OllamaConnectionError, OllamaGenerationError) so rag_service.py needs no
changes beyond the import line -- this is a drop-in swap, not a refactor.
"""

import logging
import os
import time

from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq, RateLimitError

from src.generate.config import GROQ_ACTIVE_MODEL, GROQ_API_KEY, GROQ_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)


class GroqConnectionError(Exception):
    """Raised when the Groq cloud service is unreachable or network times out."""


class GroqGenerationError(Exception):
    """Raised on HTTP error, quota failure, or unexpected response shape from Groq."""

    def __init__(self, message: str, status_code: int | None = None, is_rate_limit: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.is_rate_limit = is_rate_limit


class GroqRateLimitError(GroqGenerationError):
    """Raised specifically on HTTP 429 or rate limit / quota exhaustion."""

    def __init__(self, message: str, status_code: int = 429):
        super().__init__(message, status_code=status_code, is_rate_limit=True)


# Aliases for backward compatibility
OllamaConnectionError = GroqConnectionError
OllamaGenerationError = GroqGenerationError


_client: Groq | None = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise GroqConnectionError("GROQ_API_KEY is not set in environment.")
        _client = Groq(api_key=GROQ_API_KEY, timeout=GROQ_TIMEOUT_SECONDS)
    return _client


def generate(prompt: str, system: str | None = None, temperature: float = 0.1) -> str:
    if os.getenv("KORA_FORCE_FALLBACK", "false").lower() == "true":
        raise OllamaConnectionError("Forced fallback for E2E test session")
    client = _get_client()

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    try:
        _t0 = time.perf_counter()
        response = client.chat.completions.create(
            model=GROQ_ACTIVE_MODEL,
            messages=messages,
            temperature=temperature,
        )
        _t_groq = time.perf_counter() - _t0
        _usage = getattr(response, "usage", None)
        _tok_info = (
            f"prompt_tokens={_usage.prompt_tokens}, "
            f"completion_tokens={_usage.completion_tokens}, "
            f"total_tokens={_usage.total_tokens}"
            if _usage else "usage=unavailable"
        )
        print(f"[TIMING] groq_api_call: {_t_groq:.3f}s  (model={GROQ_ACTIVE_MODEL}, {_tok_info})")
    except RateLimitError as e:
        raise GroqRateLimitError(f"Groq rate limit / quota exceeded (429): {e}") from e
    except (APIConnectionError, APITimeoutError) as e:
        raise GroqConnectionError(f"Could not reach Groq API: {e}") from e
    except APIStatusError as e:
        if e.status_code == 429 or "rate_limit" in str(e).lower() or "quota" in str(e).lower():
            raise GroqRateLimitError(f"Groq rate limit / quota exceeded ({e.status_code}): {e}") from e
        raise GroqGenerationError(f"Groq API returned HTTP {e.status_code}: {e}", status_code=e.status_code) from e

    try:
        return response.choices[0].message.content
    except (IndexError, AttributeError) as e:
        raise GroqGenerationError(f"Unexpected response shape from Groq: {e}") from e

