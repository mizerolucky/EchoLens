"""Piper TTS: synthesizes one sentence at a time. Piper's voice runs at
22.05kHz natively; this resamples down to the project's standard 16kHz mono
PCM16 (CLAUDE.md: "resample it on the server before sending, matching the
format used everywhere else") using PyAV's resampler (already a dependency
via `av` — no new package needed), which wraps libswresample rather than a
hand-rolled interpolation.
"""

import asyncio
import logging
import time
from pathlib import Path

import av
import numpy as np
from piper import PiperVoice

logger = logging.getLogger("echolens")

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
VOICE_MODEL_PATH = MODELS_DIR / "en_US-lessac-medium.onnx"
VOICE_CONFIG_PATH = MODELS_DIR / "en_US-lessac-medium.onnx.json"
TARGET_SAMPLE_RATE = 16000

_voice: PiperVoice | None = None


def _synthesize_sync(voice: PiperVoice, text: str) -> bytes:
    """Blocking — runs on a worker thread via asyncio.to_thread (see
    synthesize() below), same reasoning as the STT providers: ONNX inference
    is CPU-bound and would otherwise stall the event loop."""
    chunks = list(voice.synthesize(text))
    if not chunks:
        return b""

    source_rate = chunks[0].sample_rate
    audio = np.concatenate([c.audio_float_array for c in chunks])

    resampler = av.AudioResampler(format="s16", layout="mono", rate=TARGET_SAMPLE_RATE)
    frame = av.AudioFrame.from_ndarray(audio.reshape(1, -1), format="flt", layout="mono")
    frame.sample_rate = source_rate

    pcm_arrays = [f.to_ndarray() for f in resampler.resample(frame)]
    # The resampler buffers internally; resample(None) flushes what's left.
    # Skipping this silently drops the tail of every sentence.
    pcm_arrays += [f.to_ndarray() for f in resampler.resample(None)]
    if not pcm_arrays:
        return b""
    return np.concatenate(pcm_arrays, axis=1).tobytes()


async def synthesize(text: str) -> bytes:
    """Returns 16kHz mono PCM16 bytes for one sentence."""
    voice = load_voice()
    return await asyncio.to_thread(_synthesize_sync, voice, text)


def load_voice() -> PiperVoice:
    global _voice
    if _voice is None:
        logger.info("Loading Piper voice '%s'...", VOICE_MODEL_PATH.name)
        started = time.perf_counter()
        _voice = PiperVoice.load(VOICE_MODEL_PATH, config_path=VOICE_CONFIG_PATH)
        logger.info("Piper voice loaded in %.1fs.", time.perf_counter() - started)
    return _voice


async def warm_up() -> None:
    """The first synthesis call is much slower than steady-state (cold ONNX
    kernels) — call this once at startup so that cost doesn't land on the
    first real turn's TTS latency number."""
    started = time.perf_counter()
    await synthesize("Warming up.")
    logger.info("Piper synthesis warmed up in %.1fs.", time.perf_counter() - started)
