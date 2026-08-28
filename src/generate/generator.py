"""
Generation backend dispatcher and automatic local failover orchestrator (P7).

Handles backend routing between Groq cloud and local Ollama (Phi-3 Mini):
  - "groq"  (default): Groq only, no fallback.
  - "local"          : Local Ollama (Phi-3 Mini) only.
  - "auto"           : Try Groq first. On HTTP 429 / quota exhaustion, log the event,
                       fail over to local Ollama for that request, and latch to local
                       for the remainder of the process to avoid hammering Groq.

Every successful answer is returned with its backend attribution ("groq" or "local").
"""

import datetime
import logging
from typing import Literal

from src.generate import groq_client, local_client
from src.generate.config import GENERATION_BACKEND
from src.generate.groq_client import (
    GroqConnectionError,
    GroqGenerationError,
    GroqRateLimitError,
)
from src.generate.local_client import (
    LocalLLMConnectionError,
    LocalLLMGenerationError,
)

logger = logging.getLogger(__name__)

# Process-level latch for "auto" mode: once Groq quota is exhausted, stay on local
_groq_quota_exhausted: bool = False


class CombinedGenerationError(Exception):
    """Raised in auto mode when Groq fails with quota error AND local fallback also fails."""


def is_failover_active() -> bool:
    """Return True if auto-failover has latched to local generation in this process."""
    return _groq_quota_exhausted


def reset_failover_state() -> None:
    """Reset the failover latch (primarily used in tests / new test sessions)."""
    global _groq_quota_exhausted
    _groq_quota_exhausted = False


def generate(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.1,
    query_summary: str | None = None,
    backend_override: str | None = None,
) -> tuple[str, Literal["groq", "local"]]:
    """
    Dispatch generation request to the configured backend with auto-failover support.

    Args:
        prompt: User query / context prompt.
        system: Optional system prompt.
        temperature: Sampling temperature.
        query_summary: Optional short query text for failover logging.
        backend_override: Optional override ("groq", "local", or "auto") for testing.

    Returns:
        tuple[str, str]: (answer_text, "groq" | "local")

    Raises:
        GroqConnectionError / GroqGenerationError: If groq mode fails.
        LocalLLMConnectionError / LocalLLMGenerationError: If local mode fails.
        CombinedGenerationError: If auto mode fails on both Groq (429) and local fallback.
    """
    global _groq_quota_exhausted

    backend = (backend_override or GENERATION_BACKEND or "groq").strip().lower()

    if backend == "local":
        answer = local_client.generate(prompt, system=system, temperature=temperature)
        return answer, "local"

    if backend == "groq":
        answer = groq_client.generate(prompt, system=system, temperature=temperature)
        return answer, "groq"

    if backend == "auto":
        # If quota was already exhausted earlier in this process, stay on local
        if _groq_quota_exhausted:
            answer = local_client.generate(prompt, system=system, temperature=temperature)
            return answer, "local"

        try:
            answer = groq_client.generate(prompt, system=system, temperature=temperature)
            return answer, "groq"
        except (GroqRateLimitError, GroqGenerationError, GroqConnectionError) as groq_err:
            # Check if this is a 429 / rate-limit / quota error / connection failure / forced fallback
            is_quota_error = (
                isinstance(groq_err, (GroqRateLimitError, GroqConnectionError))
                or getattr(groq_err, "is_rate_limit", False)
                or getattr(groq_err, "status_code", None) == 429
                or "forced fallback" in str(groq_err).lower()
            )
            if not is_quota_error:
                # Other errors (e.g. invalid auth 401, bad prompt) raise directly
                raise

            # Latch to local mode for remainder of this process
            _groq_quota_exhausted = True
            timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
            query_desc = query_summary or prompt[:80]

            log_msg = (
                f"[GENERATION FAILOVER] Timestamp: {timestamp} | "
                f"Reason: Groq rate limit / quota exhausted ({groq_err}) | "
                f"Query: {query_desc!r} | "
                f"Action: Failing over to local Ollama (Phi-3 Mini) for this and subsequent requests."
            )
            logger.warning(log_msg)
            print(f"\n⚠️  {log_msg}\n", flush=True)

            try:
                answer = local_client.generate(prompt, system=system, temperature=temperature)
                return answer, "local"
            except Exception as local_err:
                raise CombinedGenerationError(
                    f"Automatic failover failed: Groq rate limit exceeded ({groq_err}) "
                    f"AND local Ollama generation failed ({local_err})"
                ) from local_err

    raise ValueError(
        f"Unknown GENERATION_BACKEND='{backend}'. Supported values: 'groq', 'local', 'auto'."
    )
