# EchoLens

A real-time voice assistant you can interrupt mid-sentence.

Most voice demos are walkie-talkies: you talk, you wait, it talks, you wait. EchoLens
detects your voice *while the assistant is still speaking*, kills the audio instantly,
aborts the in-flight response, and listens. That's the part that's hard, and it's the
part this project is about.

<img width="947" height="676" alt="image" src="https://github.com/user-attachments/assets/e12b7ebe-3543-4800-8a33-3e092f43a270" />


## How it works

<img width="1919" height="1020" alt="image" src="https://github.com/user-attachments/assets/032c5a24-56de-42d7-8d7f-e5c7ec71deb3" />

Voice activity detection runs in the browser, inside an AudioWorklet, using Silero VAD
through ONNX Runtime Web. This is deliberate. Running it client-side means barge-in
detection has no network round trip — the moment speech is detected, playback stops
locally.

Everything downstream is coordinated by turn IDs. Each assistant response gets an ID,
every audio chunk carries it, and the client discards any chunk whose ID doesn't match
the current turn. Without this, audio from a cancelled response arrives late and plays
over the new one.

## What's actually running where

| Component | Where it runs |
|---|---|
| Silero VAD | Browser, ONNX Runtime Web |
| Speech-to-text | Chrome Web Speech API (default), or local faster-whisper, or Groq |
| Language model | Groq (`openai/gpt-oss-20b`), streaming |
| Text-to-speech | Piper, locally on CPU |

The VAD and TTS run on the machine. The language model does not — it needs a GPU this
project doesn't assume you have. Speech-to-text is switchable between three backends
with one line in `.env`, because which one is best depends on your hardware and your
network.

## Interruption

When the VAD fires speech-start during playback:

1. The client stops playback and discards every queued buffer — **before** any network
   message, so silence is immediate
2. A cancel message goes to the server carrying the turn ID
3. The server aborts the LLM stream, cancels Piper synthesis, and drops unsent audio

The VAD start threshold rises while the assistant is speaking, so its own voice leaking
into the microphone doesn't trigger a false interrupt.

## Streaming, not waiting

The assistant starts speaking before the language model has finished writing. LLM tokens
are accumulated until a sentence boundary is reached, that sentence goes straight to
Piper, and playback begins while generation continues. Time to first audio stays roughly
constant regardless of how long the full answer is.

## Latency

Measured end to end, speech-end to first audio byte. The HUD is built into the app —
toggle "Developer" to see it live.

| Stage | Typical |
|---|---|
| STT | ~0ms (Web Speech, completes while speaking) |
| LLM time-to-first-token | 650–1050ms |
| TTS first sentence | 60–500ms |

Measured on an Intel Iris Xe laptop with no discrete GPU, from Kigali. Your numbers will
differ, mostly with network distance to Groq.

## Things I tried that didn't work

**Groq for speech-to-text.** Whisper large-v3-turbo is a far better model than local
`base.en`, especially on non-American accents. But round trips from Kigali measured
2.6–6.6 seconds and varied wildly between identical requests. Compute doesn't vary by
four seconds; network does. Local `base.en` at a predictable ~1000ms beat a better model
at an unpredictable one. The backend is still in the code, switchable.

**Speculative transcription.** The idea: start transcribing before the VAD confirms
end-of-speech, so the silence window and the transcription overlap. In practice, every
mid-sentence pause cancelled and restarted the job — five Whisper runs for one sentence.
On a CPU with no spare cores, transcription time went from 630ms to 1500–7400ms and some
turns never resolved at all. Speculation trades spare compute for latency, and there was
no spare compute. Reverted.

**Chrome's Web Speech API**, which is what replaced both. It returns interim results
while you're still speaking, so transcription finishes when you stop rather than starting
then. Silero still owns turn boundaries — Web Speech's own endpointing is ignored,
because it can't detect speech during playback and therefore can't drive barge-in.

## Running it

Requires Python 3.11+, Node 20+, and Chrome.

```bash
# Backend
cd backend
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
python -m piper.download_voices en_US-ryan-high --data-dir models
uvicorn main:app --reload --port 8001
```

Download `silero_vad.onnx` from the [Silero VAD repo](https://github.com/snakers4/silero-vad)
into `frontend/public/models/`.

```bash
# Frontend
cd frontend
npm install
npm run dev
```

Copy `.env.example` to `.env` and add a [Groq API key](https://console.groq.com) (free).

Use headphones. Without them, the assistant's voice reaches the microphone and it
interrupts itself.

## Configuration

```
STT_PROVIDER=webspeech    # webspeech | local | groq
LLM_PROVIDER=groq
GROQ_API_KEY=
```

## Stack

React, Vite, FastAPI, WebSockets, ONNX Runtime Web, Silero VAD, faster-whisper, Piper.

No WebRTC — it exists to solve NAT traversal and peer-to-peer, neither of which applies
on localhost. A plain WebSocket is lower complexity at equivalent latency.
