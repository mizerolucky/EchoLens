"""Turn pipeline: LLM streaming -> sentence-boundary detection -> Piper TTS
-> WebSocket send, one sentence at a time so playback can start before the
full reply has finished generating. Subsequent sentences are synthesized and
sent in the same order they complete, so the client just queues and plays
them back to back — see frontend playback-processor.js.

Wire protocol added this phase, per turn, after the existing transcript message:
  server -> client: {"type": "tts-chunk", "turnId", "sentenceIndex", "text",
                      "llmMs"?, "ttsMs"?}   (llmMs/ttsMs only on sentenceIndex 0)
  server -> client: one binary message      16kHz mono PCM16 for that sentence
  ...repeated per sentence...
  server -> client: {"type": "tts-done", "turnId"}
                 or {"type": "llm-error", "turnId", "provider", "error"}
"""

import logging
import time

from fastapi import WebSocket

from llm import Conversation, LlmProvider, SentenceSplitter
from tts import synthesize

logger = logging.getLogger("echolens")


async def run_reply_turn(
    websocket: WebSocket,
    turn_id: str,
    user_text: str,
    conversation: Conversation,
    llm: LlmProvider,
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
        audio = await synthesize(sentence)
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

    except Exception as exc:
        # No fallback to a different provider — same philosophy as STT
        # errors: surface it, don't mask it.
        logger.exception("LLM/TTS failed for turn %s (provider=%s)", turn_id, llm.name)
        await websocket.send_json(
            {"type": "llm-error", "turnId": turn_id, "provider": llm.name, "error": str(exc)}
        )
        return

    full_reply = "".join(reply_parts).strip()
    if full_reply:
        conversation.add_turn(user_text, full_reply)

    await websocket.send_json({"type": "tts-done", "turnId": turn_id})
