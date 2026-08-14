"""Turn pipeline: LLM streaming -> sentence-boundary detection -> Piper TTS
-> WebSocket send, one sentence at a time so playback can start before the
full reply has finished generating. Subsequent sentences are synthesized and
sent in the same order they complete, so the client just queues and plays
them back to back — see frontend playback-processor.js.

main.py runs this as a background asyncio.Task instead of awaiting it
inline, so it can be cancelled mid-turn (barge-in). See TurnGate below and
main.py's cancel handling for why cancellation alone isn't enough to
guarantee a cancelled turn's audio never reaches the client — Piper's
synthesis call runs in a worker thread (tts/piper_tts.py) and can't be
preempted, only awaited out. gate.is_current(turn_id) is the actual
guarantee; task cancellation is what stops wasted work, not what stops sends.

Wire protocol, per turn, after the existing transcript message:
  server -> client: {"type": "tts-chunk", "turnId", "sentenceIndex", "text",
                      "llmMs"?, "ttsMs"?}   (llmMs/ttsMs only on sentenceIndex 0)
  server -> client: one binary message      16kHz mono PCM16 for that sentence
  ...repeated per sentence...
  server -> client: {"type": "tts-done", "turnId"}
                 or {"type": "llm-error", "turnId", "provider", "error"}
  client -> server: {"type": "cancel", "turnId"}   — barge-in, see main.py
"""

import asyncio
import logging
import time

from fastapi import WebSocket

from llm import Conversation, LlmProvider, SentenceSplitter
from tts import synthesize

logger = logging.getLogger("echolens")


class TurnGate:
    """Shared between the WS receive loop (main.py) and a turn's background
    task. The receive loop owns turn_id — it sets it when a turn starts and
    clears it on cancel. The turn task calls is_current() right before every
    send to the client. This check, not task cancellation, is what actually
    keeps a cancelled turn's audio from reaching the client."""

    def __init__(self) -> None:
        self.turn_id: str | None = None

    def is_current(self, turn_id: str) -> bool:
        return self.turn_id == turn_id


async def run_reply_turn(
    websocket: WebSocket,
    turn_id: str,
    user_text: str,
    conversation: Conversation,
    llm: LlmProvider,
    gate: TurnGate,
    voice_id: str | None = None,
) -> None:
    messages = conversation.build_messages(user_text)
    splitter = SentenceSplitter()
    reply_parts: list[str] = []
    sentence_index = 0

    llm_start = time.perf_counter()
    first_token_at: float | None = None
    llm_ms: int | None = None

    async def send_sentence(sentence: str) -> None:
        nonlocal sentence_index
        audio = await synthesize(sentence, voice_id=voice_id)

        # See TurnGate docstring: Piper ran in a worker thread that can't be
        # interrupted, so by the time we get here a cancel may already have
        # arrived while this synthesis was in flight. This is what "drop any
        # synthesized audio not yet sent" actually means in code.
        if not gate.is_current(turn_id):
            return

        header = {
            "type": "tts-chunk",
            "turnId": turn_id,
            "sentenceIndex": sentence_index,
            "text": sentence,
        }
        if sentence_index == 0:
            # ms from first LLM token to this sentence's audio being ready —
            # includes the rest of sentence 1 still streaming in, not just
            # Piper's own compute time, by the definition asked for.
            tts_first_byte_at = time.perf_counter()
            header["llmMs"] = llm_ms
            header["ttsMs"] = int((tts_first_byte_at - (first_token_at or llm_start)) * 1000)
        await websocket.send_json(header)
        await websocket.send_bytes(audio)
        sentence_index += 1

    try:
        async for token in llm.stream_reply(messages):
            if first_token_at is None:
                first_token_at = time.perf_counter()
                llm_ms = int((first_token_at - llm_start) * 1000)
            reply_parts.append(token)
            for sentence in splitter.push(token):
                await send_sentence(sentence)

        for sentence in splitter.flush():
            await send_sentence(sentence)

    except asyncio.CancelledError:
        # Barge-in. main.py's cancel handler requested this and has already
        # dropped this turn_id as "current" — the client already knows too,
        # it's the one that triggered this. No message to send; silence is
        # the message. Must re-raise: swallowing CancelledError here would
        # make this task look like it finished normally to whoever awaits it.
        logger.info("Turn %s cancelled mid-reply (barge-in)", turn_id)
        raise
    except Exception as exc:
        # No fallback to a different provider — same philosophy as STT
        # errors: surface it, don't mask it.
        logger.exception("LLM/TTS failed for turn %s (provider=%s)", turn_id, llm.name)
        if gate.is_current(turn_id):
            await websocket.send_json(
                {"type": "llm-error", "turnId": turn_id, "provider": llm.name, "error": str(exc)}
            )
        return

    # Reached only on a turn that ran to completion, uncancelled — record it
    # regardless of the gate check below, since the reply itself is real and
    # should stay in context even in the vanishingly rare case a cancel lands
    # in the gap between the loop finishing and this line.
    full_reply = "".join(reply_parts).strip()
    if full_reply:
        conversation.add_turn(user_text, full_reply)

    if gate.is_current(turn_id):
        await websocket.send_json({"type": "tts-done", "turnId": turn_id})
