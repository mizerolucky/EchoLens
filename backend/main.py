"""Phase 4: transcript -> LLM -> Piper TTS, streamed sentence by sentence.

The server no longer just transcribes — after each VAD segment is
transcribed, its text is sent to the LLM provider (backend/llm/), and as
sentences complete in the streamed reply, each one is synthesized with Piper
(backend/tts/) and sent to the client immediately (backend/pipeline.py).
Phase 5's barge-in/interruption is NOT implemented here — this always runs a
turn to completion.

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

.env is loaded from the project root (one level up from this file).
"""

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from llm import Conversation, create_llm_provider
from pipeline import run_reply_turn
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

    try:
        while True:
            header = json.loads(await websocket.receive_text())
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

            await run_reply_turn(websocket, turn_id, text, conversation, llm)
    except WebSocketDisconnect:
        pass
