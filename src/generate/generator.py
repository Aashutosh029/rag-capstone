"""Groq-only generation service."""

from typing import Literal

from src.generate import groq_client


def generate(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.1,
    query_summary: str | None = None,
    backend_override: str | None = None,
) -> tuple[str, Literal["groq"]]:
    """
    Generate an answer through Groq.

    ``backend_override`` is retained for call-site compatibility, but any value
    other than ``None`` or ``"groq"`` is rejected so generation cannot silently
    switch to another backend.
    """
    if backend_override is not None and backend_override.strip().lower() != "groq":
        raise ValueError("Only the Groq generation backend is supported.")

    answer = groq_client.generate(prompt, system=system, temperature=temperature)
    return answer, "groq"
