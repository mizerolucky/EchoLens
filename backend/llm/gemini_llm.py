"""Gemini LLM provider stub — gemini-3.5-flash-lite. Real implementation
(not a fake placeholder), but not wired up as the active provider and not
exercised by phase 4; CLAUDE.md wants this backend to exist for the
vision-capable work in a later phase.

Tested standalone against the real API while building this: the model name
is valid, but this model rejects thinking_config.thinking_budget=0 (the
usual "fully disable thinking" value) with a 400. thinking_level="low" is
what it accepts — the closest equivalent to Groq's reasoning_effort="low"
this model actually supports."""

import logging
import os
from collections.abc import AsyncIterator

from google import genai
from google.genai import types

from .base import LlmProvider

logger = logging.getLogger("echolens")

GEMINI_LLM_MODEL = "gemini-3.5-flash-lite"


def _to_gemini_role(role: str) -> str:
    # Gemini uses "model" where OpenAI-style APIs use "assistant"; system
    # messages are handled separately via GenerateContentConfig, not as a
    # message in the list.
    return "model" if role == "assistant" else "user"


class GeminiLlmProvider(LlmProvider):
    name = "gemini"

    def __init__(self, client: genai.Client):
        self._client = client

    @classmethod
    def load(cls) -> "GeminiLlmProvider":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("LLM_PROVIDER=gemini but GEMINI_API_KEY is not set in .env")
        logger.info("Using Gemini LLM provider (model=%s).", GEMINI_LLM_MODEL)
        return cls(genai.Client(api_key=api_key))

    async def stream_reply(self, messages: list[dict]) -> AsyncIterator[str]:
        system_instruction = None
        contents = []
        for message in messages:
            if message["role"] == "system":
                system_instruction = message["content"]
                continue
            contents.append(
                types.Content(
                    role=_to_gemini_role(message["role"]),
                    parts=[types.Part(text=message["content"])],
                )
            )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            thinking_config=types.ThinkingConfig(thinking_level="low"),
        )

        stream = await self._client.aio.models.generate_content_stream(
            model=f"models/{GEMINI_LLM_MODEL}",
            contents=contents,
            config=config,
        )
        async for chunk in stream:
            if chunk.text:
                yield chunk.text
