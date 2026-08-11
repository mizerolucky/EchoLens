"""Groq-hosted whisper-large-v3-turbo STT provider, via the Groq SDK."""

import io
import logging
import os
import wave

import numpy as np
from groq import AsyncGroq

from .base import SttProvider

logger = logging.getLogger("echolens")

GROQ_STT_MODEL = "whisper-large-v3-turbo"
SAMPLE_RATE = 16000


def _pcm16_wav_bytes(samples: np.ndarray) -> bytes:
    """Groq's transcription endpoint needs a real audio container — it
    doesn't accept headerless raw PCM. Our pipeline already carries audio as
    float32 @ 16kHz mono (CLAUDE.md's "16kHz mono PCM16 end to end"), and
    Groq downsamples everything to that same format internally and
    recommends WAV specifically for lowest latency — so this is just
    requantizing back to int16 and prepending a 44-byte WAV header. No
    resampling, no re-encoding, no temp file."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # int16 = 2 bytes/sample
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(pcm16.tobytes())
    return buffer.getvalue()


class GroqSttProvider(SttProvider):
    name = "groq"

    def __init__(self, client: AsyncGroq):
        self._client = client

    @classmethod
    def load(cls) -> "GroqSttProvider":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("STT_PROVIDER=groq but GROQ_API_KEY is not set in .env")
        logger.info("Using Groq STT provider (model=%s).", GROQ_STT_MODEL)
        return cls(AsyncGroq(api_key=api_key))

    async def transcribe(self, samples: np.ndarray) -> str:
        wav_bytes = _pcm16_wav_bytes(samples)
        # Deliberately not caught here: errors propagate to the caller,
        # which logs them and surfaces them to the client rather than
        # silently retrying on the local provider.
        #
        # Default (json) response_format on purpose: the SDK always parses
        # the response into its typed Transcription object regardless of
        # response_format, so asking for response_format="text" mismatches
        # what actually comes back on the wire — verified by testing both.
        response = await self._client.audio.transcriptions.create(
            model=GROQ_STT_MODEL,
            file=("segment.wav", wav_bytes, "audio/wav"),
            language="en",
        )
        return response.text.strip()
