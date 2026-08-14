"""Picks one STT backend based on the STT_PROVIDER env var. This is the only
place in the app that needs to know provider names exist — everywhere else
(main.py) talks to the SttProvider interface only."""

import os

from .base import SttProvider

DEFAULT_PROVIDER = "groq"


def create_stt_provider() -> SttProvider:
    provider_name = os.getenv("STT_PROVIDER", DEFAULT_PROVIDER).strip().lower()

    if provider_name == "groq":
        from .groq_whisper import GroqSttProvider

        return GroqSttProvider.load()

    if provider_name == "local":
        from .local_whisper import LocalWhisperProvider

        return LocalWhisperProvider.load()

    if provider_name == "webspeech":
        from .webspeech import WebSpeechProvider

        return WebSpeechProvider.load()

    raise ValueError(
        f"Unknown STT_PROVIDER '{provider_name}' — expected 'groq', 'local', or 'webspeech'"
    )
