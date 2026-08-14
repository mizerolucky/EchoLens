"""Web Speech STT "provider" — a placeholder that satisfies the SttProvider
interface so STT_PROVIDER=webspeech is selectable through the same factory
as every other backend, per "all three backends stay switchable."

Recognition actually happens client-side (Chrome's webkitSpeechRecognition;
see frontend/src/stt/useWebSpeech.js) — the browser sends already-transcribed
TEXT over the WebSocket instead of audio (main.py's "text-segment" message),
so transcribe() below is never called in normal operation. It exists so a
stray "segment" (audio) message arriving while this provider is active fails
loudly and specifically, instead of AttributeError-ing on a missing method or
silently doing the wrong thing.
"""

import numpy as np

from .base import SttProvider


class WebSpeechProvider(SttProvider):
    name = "webspeech"

    @classmethod
    def load(cls) -> "WebSpeechProvider":
        return cls()

    async def transcribe(self, samples: np.ndarray) -> str:
        raise RuntimeError(
            "WebSpeechProvider.transcribe() was called — this should be unreachable. "
            "STT_PROVIDER=webspeech means the client recognizes speech itself and sends "
            "text (a 'text-segment' message), never raw audio. If this raised, the client "
            "sent a 'segment' (audio) message instead — check frontend/src/stt/useWebSpeech.js."
        )
