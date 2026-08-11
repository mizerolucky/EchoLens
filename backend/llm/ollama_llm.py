"""Ollama LLM provider stub. Per CLAUDE.md: "an Ollama stub that is not
used yet but must exist." Real implementation against Ollama's local REST
API (no SDK needed — it's a small NDJSON-over-HTTP protocol, and httpx is
already a dependency), but there's no Ollama server assumed to be running on
this machine (CLAUDE.md: no CUDA, no discrete GPU), so this is untested —
it'll fail with a connection error if actually selected without a server
running at OLLAMA_HOST."""

import json
import logging
import os
from collections.abc import AsyncIterator

import httpx

from .base import LlmProvider

logger = logging.getLogger("echolens")

OLLAMA_MODEL = "llama3.2"  # change to whatever's pulled locally
DEFAULT_HOST = "http://localhost:11434"


class OllamaLlmProvider(LlmProvider):
    name = "ollama"

    def __init__(self, host: str):
        self._host = host

    @classmethod
    def load(cls) -> "OllamaLlmProvider":
        host = os.getenv("OLLAMA_HOST", DEFAULT_HOST)
        logger.info("Using Ollama LLM provider (model=%s, host=%s).", OLLAMA_MODEL, host)
        return cls(host)

    async def stream_reply(self, messages: list[dict]) -> AsyncIterator[str]:
        async with httpx.AsyncClient(base_url=self._host, timeout=60.0) as client:
            async with client.stream(
                "POST",
                "/api/chat",
                json={"model": OLLAMA_MODEL, "messages": messages, "stream": True},
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    payload = json.loads(line)
                    content = payload.get("message", {}).get("content")
                    if content:
                        yield content
