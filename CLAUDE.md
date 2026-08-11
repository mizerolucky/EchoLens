# Real-Time Audio-Visual AI Assistant

A local, real-time voice assistant: the user speaks, the assistant responds in
audio, and the user can interrupt it mid-sentence. It can also look at the
user's webcam or a shared screen region when asked.

This project is a portfolio piece. The end goal is a screen-recorded demo, not
a deployed product.


---

## Hard constraints

These are decisions, not suggestions. Do not revisit them or propose
alternatives unless I explicitly ask.

- **Free tools and free API tiers only.** No paid services, no paid models.
- **Local only.** No Dockerfile, no docker-compose, no deploy config, no CI
  workflows, no nginx, no Vercel/Render/Fly config. Nothing that exists to run
  this on someone else's machine.
- **WebSocket only. Never WebRTC.** No signaling server, no STUN, no TURN, no
  SFU, no peer connections. Everything runs on localhost, so a plain WebSocket
  is lower complexity at equal latency.
- **No browser storage APIs** and no database. State lives in memory.

## Machine

Windows, 16 GB RAM, Intel Iris Xe integrated graphics. **No CUDA, no discrete
GPU.** Every local model runs on CPU and competes for the same cores.

Consequences:
- Whisper is capped at `base.en` with int8 quantization. Do not suggest
  `small`, `medium`, or GPU flags.
- The LLM does not run locally. It goes through a free API.
- Assume CPU contention. Do not run STT and TTS concurrently if it can be
  avoided.

## Architecture

```
Browser                          Server (FastAPI)
-------                          ----------------
mic -> AudioWorklet
    -> Silero VAD (ONNX Runtime Web)   <-- VAD runs CLIENT-SIDE
    -> PCM16 chunks --[WebSocket]-->   faster-whisper (base.en, int8)
                                            |
                                       LLM provider interface
                                            |
    <--[WebSocket]-- PCM audio --      Piper TTS
    -> AudioWorklet playback queue
```

**VAD runs in the browser, in an AudioWorklet.** Not on the server. Two
reasons: audio is only sent when someone is actually speaking, and barge-in
needs zero network round trip.

**Audio format is 16 kHz mono PCM16 end to end.** Silero and Whisper both
expect this. Piper outputs at 22.05 kHz — resample it on the server before
sending, or use a separate AudioContext for playback. Pick one approach and
use it everywhere. Do not choose a different sample rate per file.

**All LLM access goes through one provider interface.** Backends: a fast text
provider (Groq), a vision-capable provider (Gemini), and an Ollama stub that
is not used yet but must exist. Never call a provider SDK directly from
application code.

**Video is not streamed.** Capture a single JPEG from a canvas into a one-slot
buffer, and attach the most recent frame to the request only at the moment the
user stops speaking. Same code path for webcam and `getDisplayMedia`.

**Disable model thinking/reasoning modes.** Latency is the point of this
project. Reasoning tokens before the first audio byte defeat it.

## Stack

- Frontend: React + Vite. Not Next.js. Load AudioWorklet processors with
  `new URL('./worklet.js', import.meta.url)` so Vite bundles them as separate
  files rather than inlining them.
- Backend: Python, FastAPI, WebSockets.
- VAD: Silero VAD via `onnxruntime-web`. Model at `backend/models/silero_vad.onnx`.
- STT: `faster-whisper`, `base.en`, int8.
- TTS: Piper. Voice files at `backend/models/en_US-lessac-medium.onnx` and its
  matching `.onnx.json`.

## Build phases

Build these in order. **Do not start a phase before the previous one runs.**
Do not merge phases. Do not scaffold ahead into later phases.

1. Mic -> AudioWorklet -> WebSocket -> server echoes audio back. Proves the
   audio path and the format end to end.
2. Silero VAD in the worklet. Speech start/end events visualised in the UI.
   No server involvement in the VAD decision.
3. VAD segment -> faster-whisper -> transcript displayed on screen.
4. Transcript -> LLM -> Piper -> playback queue. Stream TTS sentence by
   sentence as LLM tokens arrive, so first audio plays before generation
   finishes.
5. Barge-in. On VAD speech-start: flush the client playback queue immediately,
   send a cancel message, and on the server kill the LLM stream and the TTS
   task and drop queued chunks.
6. Frame capture and screen share, attached at turn-end. Route visual turns to
   the vision provider, everything else to the fast text provider.

## Latency HUD

Show, in the UI, the milliseconds from speech-end to first audio byte, broken
into STT / LLM / TTS segments. This is a required feature, not a nice-to-have
— it is what the demo video is built around. Instrument it from phase 3 onward
rather than bolting it on at the end.

## Known trap: acoustic echo

The assistant's own voice reaching the microphone will trigger the VAD and make
it interrupt itself.

- Request `echoCancellation`, `noiseSuppression`, and `autoGainControl` in
  `getUserMedia`.
- Raise the VAD threshold while the assistant is speaking.
- Assume headphones during testing.

Budget real time for this in phase 5. It is the difference between a demo that
works and one that talks over itself.

## Working style

- I am learning this. Explain what a change does before making it, especially
  around AudioWorklets, ONNX sessions, and async cancellation.
- Keep files small and single-purpose.
- Never commit `.env` or anything containing an API key.
- If something in this file blocks a task, say so and stop. Do not work around
  a constraint silently.