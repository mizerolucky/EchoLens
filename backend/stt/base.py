"""The STT provider interface. Mirrors the LLM provider pattern from
CLAUDE.md: application code (the WebSocket handler in main.py) only ever
talks to this interface, never to a specific SDK directly. Each backend
lives in its own file and implements this."""

from abc import ABC, abstractmethod

import numpy as np


class SttProvider(ABC):
    name: str  # short id shown in the latency HUD, e.g. "local", "groq"

    @abstractmethod
    async def transcribe(self, samples: np.ndarray) -> str:
        """samples: float32 mono @ 16kHz, range -1..1 (one VAD segment).
        Returns the transcript text.

        Raises on failure — this layer does not swallow errors or fall back
        to another provider. That decision belongs to the caller."""
        raise NotImplementedError
