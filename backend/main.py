"""WebSocket server: transcript -> LLM -> Piper TTS, streamed sentence by
sentence, with barge-in. Three interchangeable STT backends.

After each VAD segment is transcribed, its text is sent to the LLM provider
(backend/llm/), and as sentences complete in the streamed reply, each one is
synthesized with Piper (backend/tts/) and sent to the client immediately
(backend/pipeline.py).

A reply turn runs as a background asyncio.Task (via run_reply_turn) instead
of being awaited inline, specifically so this loop can keep reading incoming
messages — a "cancel" control message in particular — while a turn is still
in flight. See pipeline.py's TurnGate docstring for how a cancelled turn's
audio is kept from reaching the client.

Audio is buffered client-side and sent as one blob at speech-end, then
transcribed once — not streamed and speculatively transcribed mid-segment,
which would mean re-running Whisper on every provisional pause and would
saturate this machine's CPU.

Three STT backends, picked once at startup from STT_PROVIDER in .env
(defaults to "groq") — see backend/stt/factory.py:
  - "local": faster-whisper, on-device, CPU.
  - "groq": whisper-large-v3-turbo, hosted.
  - "webspeech": Chrome's client-side Web Speech API. The client does its
    own recognition and sends TEXT instead of audio (see "text-segment"
    below) — the server never transcribes anything for this provider.
Both STT and LLM go through provider interfaces — main.py never talks to
faster-whisper, the Groq SDK, or any other backend SDK directly.

Voice selection: every Piper voice found in backend/models/ is loaded AND
warmed up at startup (backend/tts/piper_tts.py's load_all_voices) — never
lazily, since a single voice's cold load takes ~7s and would otherwise
stall whichever turn first requests it. The client picks a voice per turn,
not per connection: it names one in each "segment"/"text-segment" message's
"voice" field (falling back to a server-side default if omitted/unknown —
see tts/piper_tts.py's _resolve_voice_id). The server keeps no memory of
"the current voice" between turns.

Wire protocol per turn, over the same /ws/audio connection:
  server -> client: one text (JSON) message   {"type": "ready", "sttProvider", "voices", "defaultVoiceId"}
                                               -- sent once, right after accept(). "voices" is
                                                  [{"id", "name", "sampleRate"}, ...] — every
                                                  loaded Piper voice, for a client-side dropdown.
  client -> server: one text (JSON) message   {"type": "segment", "turnId", "startedAt", "endedAt", "durationMs", "voice"}
  client -> server: one binary message        raw PCM16 mono @ 16kHz, the full segment
                                          OR, if sttProvider == "webspeech":
  client -> server: one text (JSON) message   {"type": "text-segment", "turnId", "startedAt", "endedAt", "durationMs", "text", "voice"}
                                               -- no binary follows; server skips transcription
                                                  entirely and uses `text` as the transcript.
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
from tts import DEFAULT_VOICE_ID, list_voices, load_all_voices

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

    await load_all_voices()

    yield


app = FastAPI(lifespan=lifespan)


@app.websocket("/ws/audio")
async def audio_session(websocket: WebSocket) -> None:
    await websocket.accept()
    stt = websocket.app.state.stt
    llm = websocket.app.state.llm
    conversation = Conversation()  # one conversation per connection

    # Tells the client which STT backend is active (so it knows whether to
    # run Web Speech itself and send text, or capture+send audio as usual),
    # and which Piper voices are available to choose from — all already
    # loaded and warmed up (see load_all_voices in lifespan above), so
    # switching to any of them mid-conversation is instant.
    await websocket.send_json(
        {
            "type": "ready",
            "sttProvider": stt.name,
            "voices": list_voices(),
            "defaultVoiceId": DEFAULT_VOICE_ID,
        }
    )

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

    async def start_reply_turn(turn_id: str, text: str, voice_id: str | None) -> None:
        """A new segment always supersedes whatever's currently replying.
        This is the safety net for that; the primary path is the client's
        explicit "cancel", which normally already did this by the time a
        new segment arrives (barge-in stops playback and sends cancel
        BEFORE it starts capturing the new segment — see
        frontend/src/audio/useAudioSession.js)."""
        nonlocal current_task
        await cancel_current_turn()
        gate.turn_id = turn_id
        current_task = asyncio.create_task(
            run_reply_turn(websocket, turn_id, text, conversation, llm, gate, voice_id=voice_id)
        )

    try:
        while True:
            header = json.loads(await websocket.receive_text())
            msg_type = header.get("type")

            if msg_type == "cancel":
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

            if msg_type == "text-segment":
                # Web Speech already did the recognition client-side —
                # nothing to transcribe, no audio follows this message.
                turn_id = header.get("turnId")
                text = (header.get("text") or "").strip()

                await websocket.send_json(
                    {
                        "type": "transcript",
                        "turnId": turn_id,
                        "text": text,
                        "sttMs": 0,  # genuinely ~0 server-side compute for this path
                        "segmentMs": header.get("durationMs"),
                        "provider": stt.name,
                    }
                )

                if not text:
                    continue

                await start_reply_turn(turn_id, text, header.get("voice"))
                continue

            if msg_type != "segment":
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

            await start_reply_turn(turn_id, text, header.get("voice"))
    except WebSocketDisconnect:
        # Connection's already gone — no send to clean up after, so just
        # cancel and don't wait; nothing left to race against.
        if current_task is not None:
            current_task.cancel()
