"""The LLM provider interface, per CLAUDE.md: "All LLM access goes through
one provider interface... Never call a provider SDK directly from
application code." Mirrors backend/stt/base.py's pattern exactly."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator


class LlmProvider(ABC):
    name: str  # short id, e.g. "groq", "gemini", "ollama"

    @abstractmethod
    def stream_reply(self, messages: list[dict]) -> AsyncIterator[str]:
        """messages: [{"role": "system"|"user"|"assistant", "content": str}, ...],
        system prompt first. Yields text chunks as they arrive — reasoning/
        thinking tokens must never be yielded here (CLAUDE.md: "Disable
        model thinking/reasoning modes"). Raises on failure."""
        raise NotImplementedError
