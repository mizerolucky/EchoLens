"""Local faster-whisper STT provider — unchanged behavior from phase 3,
just moved behind the SttProvider interface so it can sit alongside Groq."""

import asyncio
import logging
import time

import numpy as np
from faster_whisper import WhisperModel

from .base import SttProvider

logger = logging.getLogger("echolens")

# Single switch point: change this one line to try "tiny.en" instead.
WHISPER_MODEL_SIZE = "base.en"
BEAM_SIZE = 1  # greedy decoding — trades a little accuracy for speed; latency is the point

# ctranslate2's intra-op threading is compute-bound matrix math, where
# hyperthreads mostly don't help and can add contention — so this wants
# PHYSICAL cores, not os.cpu_count() (logical/hyperthreaded, 8 on this
# machine). Hardcoded because this is a fixed, known single-user dev machine
# (CLAUDE.md) — queried directly with:
#   Get-CimInstance Win32_Processor | Select NumberOfCores
# 4 physical cores on the i7-1185G7 this was built on.
CPU_THREADS = 4


class LocalWhisperProvider(SttProvider):
    name = "local"

    def __init__(self, model: WhisperModel):
        self._model = model

    @classmethod
    def load(cls) -> "LocalWhisperProvider":
        # WhisperModel(...) both loads the CTranslate2 model AND, on a
        # machine that's never run this before, downloads it from Hugging
        # Face first. That download can take a minute or two and prints its
        # own progress bar, but nothing before it says what's happening —
        # log it explicitly so it doesn't read as a hang.
        logger.info(
            "Loading faster-whisper '%s' (device=cpu, compute_type=int8)... "
            "if this is the first run, it's downloading the model from "
            "Hugging Face first — that can take a minute or two. This is "
            "NOT frozen; wait for the 'model loaded' line below.",
            WHISPER_MODEL_SIZE,
        )
        started = time.perf_counter()
        model = WhisperModel(
            WHISPER_MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            cpu_threads=CPU_THREADS,
        )
        logger.info(
            "faster-whisper model loaded in %.1fs — ready to transcribe.",
            time.perf_counter() - started,
        )
        return cls(model)

    def _transcribe_sync(self, samples: np.ndarray) -> str:
        segments, _info = self._model.transcribe(
            samples,
            language="en",
            beam_size=BEAM_SIZE,
            vad_filter=False,  # VAD already ran client-side; don't redo it here
            condition_on_previous_text=False,  # each segment is independent
            without_timestamps=True,  # timestamps aren't used; skip predicting them
        )
        return "".join(segment.text for segment in segments).strip()

    async def transcribe(self, samples: np.ndarray) -> str:
        # model.transcribe() is blocking and CPU-bound — calling it directly
        # would freeze the event loop for as long as transcription takes.
        # transcribe() also returns a lazy generator, so the real decoding
        # work happens during the join() inside _transcribe_sync, not when
        # transcribe() is called — both have to run off-thread together.
        return await asyncio.to_thread(self._transcribe_sync, samples)
