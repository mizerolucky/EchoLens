import { useCallback, useRef, useState } from 'react';
import { createSileroVad, FRAME_SAMPLES } from './silero';
import { createSpeechStateMachine } from './speechStateMachine';

const MAX_LOG_ENTRIES = 50;

const SAMPLE_RATE = 16000;
const FRAME_MS = (FRAME_SAMPLES / SAMPLE_RATE) * 1000; // 32ms

// How much audio to keep buffered before speech is even detected. The
// hysteresis in speechStateMachine.js is deliberately slow to say "yes" —
// by the time it fires speech-start, the person has usually already been
// talking for a syllable or two. Without this, every segment would clip its
// own beginning. Rounds up to whole 32ms frames, so ~300ms becomes 320ms.
const PRE_ROLL_MS = 300;
const PRE_ROLL_FRAMES = Math.ceil(PRE_ROLL_MS / FRAME_MS);

function concatFrames(frames) {
  const total = frames.reduce((sum, f) => sum + f.length, 0);
  const out = new Float32Array(total);
  let offset = 0;
  for (const frame of frames) {
    out.set(frame, offset);
    offset += frame.length;
  }
  return out;
}

// Mirrors the conversion capture-processor.js does continuously — done here
// once per finished segment instead.
function floatToPcm16(float32) {
  const pcm16 = new Int16Array(float32.length);
  for (let i = 0; i < float32.length; i++) {
    const sample = Math.max(-1, Math.min(1, float32[i]));
    pcm16[i] = sample < 0 ? sample * 32768 : sample * 32767;
  }
  return pcm16;
}

/**
 * Feeds 512-sample frames (from the capture worklet) through the Silero VAD
 * engine and the speech state machine, in order. Frames are queued and
 * drained one at a time — never run concurrently, since the engine's
 * recurrent state depends on strict ordering.
 *
 * Also owns pre-roll buffering and segment capture. This has to live in the
 * same frame loop as the VAD decision, not a separate consumer of the frame
 * stream: seeding a segment from the pre-roll buffer only comes out correct
 * (no gap, no duplicate frame) if the buffer snapshot and the "start
 * appending new frames" flip happen atomically, in the same synchronous step
 * that produces the speech-start event. Splitting that across two hooks
 * driven by React state would race.
 *
 * `onSegment({ pcm16, durationMs, startedAt, endedAt })` fires once per real
 * (non-blip) speech segment, pcm16 already converted for the wire. Audio is
 * buffered client-side and sent as one blob at speech-end — not streamed
 * mid-segment, since re-running Whisper on every provisional pause would
 * saturate this machine's CPU. Transcribe once, after speech-end, full stop.
 *
 * `onSpeechStart(event)` fires at the same moment, before onBargeIn — purely
 * informational, for callers that need to know a new utterance has begun
 * without waiting for it to finish (e.g. resetting a client-side speech
 * recognizer's accumulated text so stray noise from the previous gap can't
 * leak into the new segment — see useWebSpeech.js).
 *
 * `isAssistantSpeakingRef` (a ref, read synchronously every frame — not
 * React state, same reasoning as probabilityBarRef below) is provided by
 * the caller. When it's true, speech-start uses VAD_START_THRESHOLD_ELEVATED
 * instead of the normal threshold (echo suppression), and if a speech-start
 * still fires anyway, `onBargeIn()` is called — it cleared the higher bar,
 * so it's a real interruption, not the assistant hearing itself.
 *
 * The live probability is written straight to a DOM node via probabilityBarRef
 * instead of React state, since it updates ~31 times/sec (same reasoning as
 * the input level meter). isSpeaking and the event log change rarely enough
 * that React state is fine for them.
 */
export function useVad(onSegment, onBargeIn, isAssistantSpeakingRef, onSpeechStart) {
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [events, setEvents] = useState([]);
  const probabilityBarRef = useRef(null);

  const vadRef = useRef(null); // lazy Silero engine instance
  const machineRef = useRef(createSpeechStateMachine());
  const queueRef = useRef([]);
  const drainingRef = useRef(false);

  const ringBufferRef = useRef([]); // last PRE_ROLL_FRAMES frames, always kept warm
  const segmentFramesRef = useRef(null); // non-null only while a segment is active

  const getVad = useCallback(async () => {
    if (!vadRef.current) {
      vadRef.current = await createSileroVad();
    }
    return vadRef.current;
  }, []);

  const drainQueue = useCallback(async () => {
    if (drainingRef.current) return;
    drainingRef.current = true;
    try {
      const vad = await getVad();
      while (queueRef.current.length > 0) {
        const frame = queueRef.current.shift();
        const probability = await vad.processFrame(frame);

        const bar = probabilityBarRef.current;
        if (bar) bar.style.width = `${Math.round(probability * 100)}%`;

        // Always maintain the pre-roll buffer, and append to an in-progress
        // segment, BEFORE evaluating the state machine below. That way the
        // frame that ends up triggering speech-start is already the most
        // recent entry in the ring buffer snapshot taken for it.
        ringBufferRef.current.push(frame);
        if (ringBufferRef.current.length > PRE_ROLL_FRAMES) {
          ringBufferRef.current.shift();
        }
        if (segmentFramesRef.current) {
          segmentFramesRef.current.push(frame);
        }

        const assistantSpeaking = isAssistantSpeakingRef?.current ?? false;
        const event = machineRef.current.update(probability, Date.now(), {
          elevated: assistantSpeaking,
        });
        if (event) {
          if (event.type === 'speech-start') {
            // Seed with everything currently buffered — its last frame IS
            // this one, so nothing is lost and nothing is double-counted.
            segmentFramesRef.current = [...ringBufferRef.current];
            onSpeechStart?.(event);
            // Cleared the elevated threshold while the assistant was
            // talking — a real interruption, not the assistant's own voice
            // leaking into the mic. Trigger barge-in immediately, in the
            // same synchronous step, before evaluating anything else.
            if (assistantSpeaking) {
              onBargeIn?.();
            }
          } else if (event.type === 'speech-end') {
            const frames = segmentFramesRef.current;
            segmentFramesRef.current = null;
            if (frames && frames.length > 0) {
              const audio = concatFrames(frames);
              onSegment?.({
                pcm16: floatToPcm16(audio),
                durationMs: Math.round((audio.length / SAMPLE_RATE) * 1000),
                startedAt: event.startedAt,
                endedAt: event.at,
              });
            }
          } else if (event.type === 'blip-ignored') {
            segmentFramesRef.current = null;
          }

          setIsSpeaking(event.type === 'speech-start');
          setEvents((prev) => [event, ...prev].slice(0, MAX_LOG_ENTRIES));
        }
      }
    } finally {
      drainingRef.current = false;
    }
  }, [getVad, onSegment, onBargeIn, isAssistantSpeakingRef, onSpeechStart]);

  const pushFrame = useCallback(
    (frame) => {
      queueRef.current.push(frame);
      drainQueue();
    },
    [drainQueue],
  );

  const reset = useCallback(() => {
    queueRef.current = [];
    machineRef.current = createSpeechStateMachine();
    vadRef.current?.reset();
    ringBufferRef.current = [];
    segmentFramesRef.current = null;
    setIsSpeaking(false);
    setEvents([]);
    const bar = probabilityBarRef.current;
    if (bar) bar.style.width = '0%';
  }, []);

  // Appends a barge-in event to the same log as VAD's own events, so the UI
  // shows one unified chronological history. Called by App.jsx once it's
  // actually carried out the interrupt (client-side stop + cancel send) —
  // useVad only detects that a barge-in should happen, it doesn't own
  // playback or the WebSocket, so it can't fill in turnId/elapsedMs itself.
  const logInterrupt = useCallback(({ turnId, elapsedMs }) => {
    setEvents((prev) =>
      [{ type: 'interrupt', at: Date.now(), turnId, elapsedMs }, ...prev].slice(
        0,
        MAX_LOG_ENTRIES,
      ),
    );
  }, []);

  return { isSpeaking, events, pushFrame, probabilityBarRef, reset, logInterrupt };
}
