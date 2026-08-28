import logging

import httpx

from src.generate.config import ACTIVE_MODEL, OLLAMA_BASE_URL, TIMEOUT_SECONDS

logger = logging.getLogger(__name__)


class OllamaConnectionError(Exception):
    """Ollama isn't reachable at all (service not running)."""


class OllamaGenerationError(Exception):
    """Ollama responded but generation failed or returned an unexpected shape."""


def generate(prompt: str, system: str | None = None, temperature: float = 0.1) -> str:
    """
    Calls local Ollama /api/chat (non-streaming).

    Raises OllamaConnectionError if `ollama serve` isn't running.
    Raises OllamaGenerationError on timeout or malformed response.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": ACTIVE_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }

    try:
        resp = httpx.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
    except httpx.ConnectError as e:
        raise OllamaConnectionError(
            f"Cannot reach Ollama at {OLLAMA_BASE_URL}. Is `ollama serve` running "
            f"and is `{ACTIVE_MODEL}` pulled (`ollama pull {ACTIVE_MODEL}`)?"
        ) from e
    except httpx.TimeoutException as e:
        raise OllamaGenerationError(
            f"Generation timed out after {TIMEOUT_SECONDS}s on model {ACTIVE_MODEL}. "
            f"Expected on CPU for the 8b demo model under load — consider raising "
            f"TIMEOUT_SECONDS or switching OLLAMA_ACTIVE_MODE=dev."
        ) from e
    except httpx.HTTPStatusError as e:
        raise OllamaGenerationError(
            f"Ollama returned {e.response.status_code}: {e.response.text}"
        ) from e

    data = resp.json()
    try:
        return data["message"]["content"]
    except (KeyError, TypeError) as e:
        raise OllamaGenerationError(f"Unexpected Ollama response shape: {data}") from e
