"""Picks one LLM backend based on the LLM_PROVIDER env var — the only place
in the app that needs to know provider names exist. Mirrors
backend/stt/factory.py exactly."""

import os

from .base import LlmProvider

DEFAULT_PROVIDER = "groq"


def create_llm_provider() -> LlmProvider:
    provider_name = os.getenv("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()

    if provider_name == "groq":
        from .groq_llm import GroqLlmProvider

        return GroqLlmProvider.load()

    if provider_name == "gemini":
        from .gemini_llm import GeminiLlmProvider

        return GeminiLlmProvider.load()

    if provider_name == "ollama":
        from .ollama_llm import OllamaLlmProvider

        return OllamaLlmProvider.load()

    raise ValueError(
        f"Unknown LLM_PROVIDER '{provider_name}' — expected 'groq', 'gemini', or 'ollama'"
    )
