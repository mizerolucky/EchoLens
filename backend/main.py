"""Phase 4 + 5: transcript -> LLM -> Piper TTS, streamed sentence by
sentence, with barge-in.

The server no longer just transcribes — after each VAD segment is
transcribed, its text is sent to the LLM provider (backend/llm/), and as
sentences complete in the streamed reply, each one is synthesized with Piper
(backend/tts/) and sent to the client immediately (backend/pipeline.py).

Phase 5: a reply turn now runs as a background asyncio.Task (via
run_reply_turn) instead of being awaited inline, specifically so this loop
can keep reading incoming messages — a "cancel" control message in
particular — while a turn is still in flight. See pipeline.py's TurnGate
docstring for how a cancelled turn's audio is kept from reaching the client.

Both STT and LLM go through provider interfaces — main.py never talks to
faster-whisper, the Groq SDK, or any other backend SDK directly. Which
backend is active is picked once at startup from STT_PROVIDER / LLM_PROVIDER
in .env (both default to "groq"); see backend/stt/factory.py and
backend/llm/factory.py.

Wire protocol per turn, over the same /ws/audio connection:
  client -> server: one text (JSON) message   {"type": "segment", "turnId", "startedAt", "endedAt", "durationMs"}
  client -> server: one binary message        raw PCM16 mono @ 16kHz, the full segment
  server -> client: one text (JSON) message   {"type": "transcript", "turnId", "text", "sttMs", "segmentMs", "provider"}
                                          or   {"type": "transcript-error", "turnId", "provider", "error"}
  server -> client: N x (JSON "tts-chunk" header + binary PCM16 audio), one pair per sentence — see pipeline.py
  server -> client: one text (JSON) message   {"type": "tts-done", "turnId"}
                                          or   {"type": "llm-error", "turnId", "provider", "error"}
  client -> server: one text (JSON) message   {"type": "cancel", "turnId"}   -- barge-in, see below

.env is loaded from the project root (one level up from this file).
"""

import asyncio
import contextlib
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from llm import Conversation, create_llm_provider
from pipeline import TurnGate, run_reply_turn
from stt import create_stt_provider
from tts import warm_up as warm_up_tts

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("echolens")

SAMPLE_RATE = 16000


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.stt = create_stt_provider()
    logger.info("STT provider ready: %s", app.state.stt.name)

    app.state.llm = create_llm_provider()
    logger.info("LLM provider ready: %s", app.state.llm.name)

    await warm_up_tts()

    yield


app = FastAPI(lifespan=lifespan)


@app.websocket("/ws/audio")
async def audio_session(websocket: WebSocket) -> None:
    await websocket.accept()
    stt = websocket.app.state.stt
    llm = websocket.app.state.llm
    conversation = Conversation()  # one conversation per connection

    gate = TurnGate()
    current_task: asyncio.Task | None = None

    async def cancel_current_turn() -> None:
        """Cancels whatever turn is running and waits for it to actually
        stop before returning. That wait matters: two tasks must never both
        be sending on the same WebSocket at once, so nothing may start a new
        turn (or read the next message) until this one has fully unwound —
        see pipeline.py's docstring for why that wait is bounded but not
        instant (Piper's synthesis thread can't be preempted mid-sentence)."""
        nonlocal current_task
        if current_task is not None and not current_task.done():
            current_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await current_task
        current_task = None

    try:
        while True:
            header = json.loads(await websocket.receive_text())

            if header.get("type") == "cancel":
                cancelled_turn_id = header.get("turnId")
                if gate.is_current(cancelled_turn_id):
                    logger.info("Barge-in: cancelling turn %s", cancelled_turn_id)
                    await cancel_current_turn()
                    gate.turn_id = None
                else:
                    # Already finished, already cancelled, or a stale
                    # message — nothing to do. Not an error.
                    logger.info(
                        "Ignoring cancel for turn %s (current turn is %s)",
                        cancelled_turn_id,
                        gate.turn_id,
                    )
                continue

            if header.get("type") != "segment":
                continue

            turn_id = header.get("turnId")
            audio_bytes = await websocket.receive_bytes()
            samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

            started = time.perf_counter()
            try:
                text = await stt.transcribe(samples)
            except Exception as exc:
                # Deliberately not falling back to another provider here —
                # a failure should be visible, not silently masked by a
                # different backend answering instead.
                logger.exception("STT provider '%s' failed for turn %s", stt.name, turn_id)
                await websocket.send_json(
                    {
                        "type": "transcript-error",
                        "turnId": turn_id,
                        "provider": stt.name,
                        "error": str(exc),
                    }
                )
                continue
            stt_ms = int((time.perf_counter() - started) * 1000)

            await websocket.send_json(
                {
                    "type": "transcript",
                    "turnId": turn_id,
                    "text": text,
                    "sttMs": stt_ms,
                    "segmentMs": header.get("durationMs"),
                    "provider": stt.name,
                }
            )

            if not text:
                continue  # nothing to reply to (silence/noise segment)

            # A new segment always supersedes whatever's currently replying.
            # This is the safety net for that; the primary path is the
            # client's explicit "cancel" above, which normally already did
            # this by the time a new segment arrives (barge-in stops
            # playback and sends cancel BEFORE it starts capturing the new
            # segment — see frontend/src/audio/useAudioSession.js).
            await cancel_current_turn()
            gate.turn_id = turn_id
            current_task = asyncio.create_task(
                run_reply_turn(websocket, turn_id, text, conversation, llm, gate)
            )
    except WebSocketDisconnect:
        # Connection's already gone — no send to clean up after, so just
        # cancel and don't wait; nothing left to race against.
        if current_task is not None:
            current_task.cancel()
