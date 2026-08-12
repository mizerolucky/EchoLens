// Turns a raw per-frame speech probability into speech-start / speech-end
// events, with hysteresis so the state doesn't flap during a single
// utterance. Tune these values here — nowhere else references the numbers
// directly.
export const VAD_START_THRESHOLD = 0.5; // probability needed to declare speech has begun
export const VAD_END_THRESHOLD = 0.35; // probability must drop below this to start counting silence
export const VAD_END_SILENCE_MS = 400; // silence below VAD_END_THRESHOLD must last this long to end speech
export const VAD_MIN_SPEECH_MS = 200; // segments shorter than this are discarded as noise blips

// Phase 5 echo suppression: while the assistant's own audio is playing out
// of the speakers, some of it inevitably leaks back into the mic (even with
// echoCancellation on). Using this higher bar instead of VAD_START_THRESHOLD
// during that window means only a real, clearly-louder interruption counts
// as a barge-in — not the assistant hearing itself. See useVad.js, which
// decides per-frame whether this applies.
export const VAD_START_THRESHOLD_ELEVATED = 0.7;

/**
 * Call `update(probability, now, { elevated })` once per VAD frame (in frame
 * order — this is stateful). `elevated` (default false) swaps in
 * VAD_START_THRESHOLD_ELEVATED for the start check only — everything else
 * about ending/discarding speech is unchanged, since that's about the
 * user's own voice trailing off, not about the assistant. Returns null most
 * of the time, or one event object when a transition happens:
 *   { type: 'speech-start', at }
 *   { type: 'speech-end', at, startedAt, duration }   — a real utterance
 *   { type: 'blip-ignored', at, startedAt, duration } — too short, discarded
 *
 * `isSpeaking()` reflects the live state, including the ~400ms hangover
 * after voice drops out — that hangover is the point of the hysteresis, so
 * the indicator intentionally doesn't clear the instant probability dips.
 */
export function createSpeechStateMachine() {
  let state = 'silence'; // 'silence' | 'speech'
  let speechStartAt = null;
  let silenceStartAt = null;

  function update(probability, now, { elevated = false } = {}) {
    if (state === 'silence') {
      const startThreshold = elevated ? VAD_START_THRESHOLD_ELEVATED : VAD_START_THRESHOLD;
      if (probability >= startThreshold) {
        state = 'speech';
        speechStartAt = now;
        silenceStartAt = null;
        return { type: 'speech-start', at: now };
      }
      return null;
    }

    // state === 'speech'
    if (probability < VAD_END_THRESHOLD) {
      if (silenceStartAt === null) silenceStartAt = now;
      if (now - silenceStartAt < VAD_END_SILENCE_MS) return null;

      // Silence has held long enough: speech is over. Duration counts up to
      // where the silence began, not up to now — the 600ms hangover itself
      // isn't part of the utterance.
      const startedAt = speechStartAt;
      const duration = silenceStartAt - speechStartAt;
      state = 'silence';
      speechStartAt = null;
      silenceStartAt = null;

      if (duration < VAD_MIN_SPEECH_MS) {
        return { type: 'blip-ignored', at: now, startedAt, duration };
      }
      return { type: 'speech-end', at: now, startedAt, duration };
    }

    // Probability recovered above the end threshold: still speaking, cancel
    // any pending silence timer.
    silenceStartAt = null;
    return null;
  }

  function isSpeaking() {
    return state === 'speech';
  }

  return { update, isSpeaking };
}
