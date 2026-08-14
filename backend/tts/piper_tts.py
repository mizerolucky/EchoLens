"""Piper TTS: synthesizes one sentence at a time, with a selectable voice.

Every voice found in backend/models/ (any *.onnx with a matching
*.onnx.json) is loaded AND warmed up at startup — see load_all_voices(),
called once from main.py's lifespan. Loading alone takes ~7s per voice, and
the first synthesis call after loading is separately much slower than
steady-state (cold ONNX kernels); if either cost were paid lazily on first
use, switching voices mid-conversation would stall that turn. Paying both
costs for every voice up front, concurrently, is what makes switching
instant.

Piper voices don't all share one sample rate — this reads each voice's own
native rate from its .onnx.json (`audio.sample_rate`) rather than assuming
22050, and resamples down to the project's standard 16kHz mono PCM16
(CLAUDE.md: "resample it on the server before sending, matching the format
used everywhere else") using PyAV's resampler (already a dependency via
`av` — no new package needed), which wraps libswresample rather than a
hand-rolled interpolation. Getting the source rate wrong per-voice would
play that voice back at the wrong pitch/speed without ever raising an error.
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from piper import PiperVoice

logger = logging.getLogger("echolens")

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
TARGET_SAMPLE_RATE = 16000

# Single switch point for which voice a turn gets when it doesn't name one
# (or names one that isn't among the voices actually found on this machine).
DEFAULT_VOICE_ID = "en_US-ryan-high"

# Speaker gender isn't in Piper's .onnx.json in any structured way (checked
# — none of these four configs have a gender field), so it can't be derived
# the way accent is below. Hardcoded because this is a fixed, known voice
# set for a local demo (same reasoning stt/local_whisper.py hardcodes
# CPU_THREADS) — verified against Piper's own voice catalog (tts.ai/voices/
# piper; "lessac" specifically confirmed as a male speaker, not guessed —
# it's easy to conflate with the female-sounding name), not assumed from the
# name alone (hfc_female is the one case the name itself is reliable).
# Add an entry here for any new voice dropped into models/; omitted voices
# just show no gender.
_KNOWN_GENDER = {
    "en_US-ryan-high": "Male",
    "en_GB-alan-medium": "Male",
    "en_US-lessac-medium": "Male",
    "en_US-hfc_female-medium": "Female",
}

# Accent, unlike gender, *is* reliably derivable — every voice id starts
# with its language/region code (see discover_voice_ids/_display_name).
_ACCENT_BY_LANG = {
    "en_US": "US English",
    "en_GB": "British English",
}


@dataclass
class LoadedVoice:
    id: str
    name: str  # friendly display name, e.g. "Ryan" — see _display_name
    accent: str  # e.g. "US English"
    gender: str | None  # e.g. "Male" — None if not in _KNOWN_GENDER
    voice: PiperVoice
    sample_rate: int  # this voice's own native output rate, from its .onnx.json


_voices: dict[str, LoadedVoice] = {}


def discover_voice_ids() -> list[str]:
    """Every *.onnx file in models/ that has a matching *.onnx.json is a
    Piper voice — silero_vad.onnx has no such pair, so it's excluded
    without needing to special-case it by name."""
    return sorted(
        onnx_path.stem
        for onnx_path in MODELS_DIR.glob("*.onnx")
        if onnx_path.with_suffix(".onnx.json").exists()
    )


def _display_name(voice_id: str) -> str:
    # "en_US-ryan-high" -> "Ryan"; "en_US-hfc_female-medium" -> "Hfc Female"
    # (kept as one name, not split further — that's genuinely how this
    # voice is identified, it doesn't have a separate human first name the
    # way the others do).
    parts = voice_id.split("-")
    if len(parts) >= 3:
        return "-".join(parts[1:-1]).replace("_", " ").title()
    return voice_id


def _accent(voice_id: str) -> str:
    lang = voice_id.split("-")[0]  # "en_US" from "en_US-ryan-high"
    return _ACCENT_BY_LANG.get(lang, lang)


def _load_one_voice_sync(voice_id: str) -> LoadedVoice:
    """Blocking — always called via asyncio.to_thread (see load_all_voices).
    Loads the model AND runs one throwaway synthesis to warm up its ONNX
    kernels, so this voice's first real use is never the slow one."""
    onnx_path = MODELS_DIR / f"{voice_id}.onnx"
    config_path = MODELS_DIR / f"{voice_id}.onnx.json"

    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    sample_rate = config["audio"]["sample_rate"]

    logger.info("Loading Piper voice '%s' (native %d Hz)...", voice_id, sample_rate)
    started = time.perf_counter()
    voice = PiperVoice.load(onnx_path, config_path=config_path)
    list(voice.synthesize("Warming up."))  # discard output — this is just to warm the kernels
    logger.info(
        "Piper voice '%s' loaded and warmed up in %.1fs.",
        voice_id,
        time.perf_counter() - started,
    )
    return LoadedVoice(
        id=voice_id,
        name=_display_name(voice_id),
        accent=_accent(voice_id),
        gender=_KNOWN_GENDER.get(voice_id),
        voice=voice,
        sample_rate=sample_rate,
    )


async def load_all_voices() -> None:
    """Call once at startup, before any turn can request synthesis — see
    main.py's lifespan. Loads every voice found in models/ CONCURRENTLY
    (each is a blocking ONNX load; asyncio.to_thread per voice lets them
    overlap instead of paying ~7s+ per voice in series)."""
    voice_ids = discover_voice_ids()
    if not voice_ids:
        raise RuntimeError(f"No Piper voices found in {MODELS_DIR}")

    logger.info("Found %d Piper voice(s): %s", len(voice_ids), ", ".join(voice_ids))
    started = time.perf_counter()
    loaded = await asyncio.gather(*(asyncio.to_thread(_load_one_voice_sync, vid) for vid in voice_ids))
    for lv in loaded:
        _voices[lv.id] = lv
    logger.info(
        "All %d Piper voice(s) ready in %.1fs (loaded concurrently).",
        len(loaded),
        time.perf_counter() - started,
    )


def _resolve_voice_id(voice_id: str | None) -> str:
    if voice_id and voice_id in _voices:
        return voice_id
    if DEFAULT_VOICE_ID in _voices:
        return DEFAULT_VOICE_ID
    # DEFAULT_VOICE_ID itself isn't among the voices actually found on this
    # machine — use whichever loaded rather than crash.
    return next(iter(_voices))


def list_voices() -> list[dict]:
    """For the "ready" message — see main.py."""
    return [
        {
            "id": lv.id,
            "name": lv.name,
            "accent": lv.accent,
            "gender": lv.gender,
            "sampleRate": lv.sample_rate,
        }
        for lv in _voices.values()
    ]


def _synthesize_sync(loaded: LoadedVoice, text: str) -> bytes:
    """Blocking — runs on a worker thread via asyncio.to_thread (see
    synthesize() below), same reasoning as the STT providers: ONNX inference
    is CPU-bound and would otherwise stall the event loop."""
    chunks = list(loaded.voice.synthesize(text))
    if not chunks:
        return b""

    audio = np.concatenate([c.audio_float_array for c in chunks])

    resampler = av.AudioResampler(format="s16", layout="mono", rate=TARGET_SAMPLE_RATE)
    frame = av.AudioFrame.from_ndarray(audio.reshape(1, -1), format="flt", layout="mono")
    frame.sample_rate = loaded.sample_rate  # THIS voice's own rate, not a shared/hardcoded one

    pcm_arrays = [f.to_ndarray() for f in resampler.resample(frame)]
    # The resampler buffers internally; resample(None) flushes what's left.
    # Skipping this silently drops the tail of every sentence.
    pcm_arrays += [f.to_ndarray() for f in resampler.resample(None)]
    if not pcm_arrays:
        return b""
    return np.concatenate(pcm_arrays, axis=1).tobytes()


async def synthesize(text: str, voice_id: str | None = None) -> bytes:
    """Returns 16kHz mono PCM16 bytes for one sentence, using `voice_id`
    (falls back to DEFAULT_VOICE_ID, then to whatever's loaded, if missing
    or unrecognized — see _resolve_voice_id). All voices are already loaded
    and warmed up by the time this is ever called."""
    loaded = _voices[_resolve_voice_id(voice_id)]
    return await asyncio.to_thread(_synthesize_sync, loaded, text)
