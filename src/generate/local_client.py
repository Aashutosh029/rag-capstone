"""
Local Ollama generation client (P7 fallback / offline support).

Uses Ollama's local HTTP API (default http://localhost:11434) to run
Phi 3 Mini (3.8B params, Q4 quantization, ~2.3GB download via `ollama pull phi3`).

Provides a single-model local generation path designed to run comfortably on
dev hardware (16GB RAM, CPU-only) without memory pressure.
"""

import logging
import httpx

from src.generate.config import LOCAL_MODEL, LOCAL_TIMEOUT_SECONDS, OLLAMA_BASE_URL

logger = logging.getLogger(__name__)


class LocalLLMConnectionError(Exception):
    """Raised when the local Ollama service is unreachable."""


class LocalLLMGenerationError(Exception):
    """Raised on timeout, HTTP error, unpulled model, or malformed response from Ollama."""


# Backward compatibility aliases
OllamaConnectionError = LocalLLMConnectionError
OllamaGenerationError = LocalLLMGenerationError


def generate(prompt: str, system: str | None = None, temperature: float = 0.1) -> str:
    """
    Call local Ollama /api/chat endpoint (non-streaming).

    Args:
        prompt: User query / context prompt.
        system: Optional system instruction prompt.
        temperature: Sampling temperature (default 0.1 for grounded answers).

    Returns:
        str: Generated assistant response text.

    Raises:
        LocalLLMConnectionError: If Ollama is not running (`ollama serve`).
        LocalLLMGenerationError: If model is not pulled, request times out, or error occurs.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": LOCAL_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
        },
    }

    try:
        resp = httpx.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=LOCAL_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
    except httpx.ConnectError as e:
        raise LocalLLMConnectionError(
            f"Cannot connect to local Ollama at {OLLAMA_BASE_URL}. "
            f"Please ensure Ollama is installed and running (`ollama serve`). "
            f"Details: {e}"
        ) from e
    except httpx.TimeoutException as e:
        raise LocalLLMGenerationError(
            f"Local generation timed out after {LOCAL_TIMEOUT_SECONDS}s on model '{LOCAL_MODEL}'. "
            f"Details: {e}"
        ) from e
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            raise LocalLLMGenerationError(
                f"Model '{LOCAL_MODEL}' not found in local Ollama library. "
                f"Please run `ollama pull {LOCAL_MODEL}` to download the model first. "
                f"Response: {e.response.text}"
            ) from e
        raise LocalLLMGenerationError(
            f"Ollama returned HTTP error {e.response.status_code}: {e.response.text}"
        ) from e

    try:
        data = resp.json()
        return data["message"]["content"]
    except (KeyError, TypeError, ValueError) as e:
        raise LocalLLMGenerationError(
            f"Unexpected response structure from Ollama: {resp.text}"
        ) from e
