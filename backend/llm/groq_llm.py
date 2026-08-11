"""Groq LLM provider — openai/gpt-oss-20b, streamed, low reasoning effort.
This is the active, tested backend for phase 4."""

import logging
import os
from collections.abc import AsyncIterator

from groq import AsyncGroq

from .base import LlmProvider

logger = logging.getLogger("echolens")

GROQ_LLM_MODEL = "openai/gpt-oss-20b"


class GroqLlmProvider(LlmProvider):
    name = "groq"

    def __init__(self, client: AsyncGroq):
        self._client = client

    @classmethod
    def load(cls) -> "GroqLlmProvider":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("LLM_PROVIDER=groq but GROQ_API_KEY is not set in .env")
        logger.info("Using Groq LLM provider (model=%s).", GROQ_LLM_MODEL)
        return cls(AsyncGroq(api_key=api_key))

    async def stream_reply(self, messages: list[dict]) -> AsyncIterator[str]:
        stream = await self._client.chat.completions.create(
            model=GROQ_LLM_MODEL,
            messages=messages,
            stream=True,
            # gpt-oss models always do some reasoning; "low" minimizes it.
            # CLAUDE.md: latency is the point, reasoning tokens before the
            # first audio byte defeat it. delta.content below only ever
            # carries the final answer text, never reasoning traces.
            reasoning_effort="low",
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
