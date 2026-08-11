"""Phase 1: audio loopback.

FastAPI WebSocket endpoint that receives binary PCM16 audio chunks from the
browser and immediately sends the identical bytes back. This proves the
mic -> WebSocket -> playback path works before any VAD, STT, LLM, or TTS is
wired in.

.env is loaded from the project root (one level up from this file) so the
provider keys are available to later phases. Nothing here reads them yet.
"""

from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

app = FastAPI()


@app.websocket("/ws/audio")
async def audio_loopback(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            chunk = await websocket.receive_bytes()
            await websocket.send_bytes(chunk)
    except WebSocketDisconnect:
        pass
