import { useCallback, useRef, useState } from 'react';

const RECOGNITION_LANG = 'en-US';

// How long takeFinalText waits, after Silero's speech-end, for Chrome to
// catch up on recognizing what was just said before giving up and sending
// whatever's accumulated so far. Necessary because Silero's speech-end is a
// purely acoustic signal (energy dropped and stayed low) — it fires with no
// awareness of whether Web Speech's recognition pipeline has caught up on
// the last word or two, which has its own processing latency independent
// of its endpointing. Tune here if transcripts still clip words (raise it)
// or replies feel laggy (lower it).
const FINAL_RESULT_GRACE_MS = 250;

function getSpeechRecognitionCtor() {
  return window.webkitSpeechRecognition || window.SpeechRecognition || null;
}

/**
 * Wraps Chrome's Web Speech API as a pure text accumulator for the
 * "webspeech" STT provider. It NEVER decides when a turn ends — Silero VAD
 * still owns that entirely, exactly as it did before this provider existed.
 * Web Speech has its own internal endpointing (even with continuous=true,
 * it marks results isFinal on its own schedule, usually shorter than
 * Silero's tuned hysteresis) — if that were allowed to trigger anything,
 * it would race Silero's speech-end and turns would get cut short or sent
 * more than once. So onresult only ever appends text into a buffer; the
 * only thing that ever reads/clears that buffer is App.jsx, in response to
 * Silero's own speech-start (reset) and speech-end (takeFinalText) events.
 *
 * Quirks handled, both logged visibly (console + the `status`/`lastError`
 * state below, rendered in the UI):
 *   - Chrome stops recognition after a period of silence even with
 *     continuous=true. onend restarts it automatically unless stop() was
 *     called deliberately.
 *   - onerror fires on network loss (the actual recognition happens via a
 *     remote Google service, despite this being a client-side API).
 */
export function useWebSpeech() {
  const [interimText, setInterimText] = useState('');
  const [status, setStatus] = useState('idle'); // idle | listening | restarting | error
  const [lastError, setLastError] = useState(null);

  const recognitionRef = useRef(null);
  const shouldRunRef = useRef(false); // true between start() and stop(); tells onend whether to auto-restart
  const finalTextRef = useRef(''); // accumulated final text since the last reset/take
  // Mirrors interimText but read synchronously (no React batching delay) by
  // takeFinalText below, which can be called from a callback chain that
  // needs the latest value immediately, not whatever the last completed
  // render happened to close over.
  const interimTextRef = useRef('');

  const setInterim = useCallback((value) => {
    interimTextRef.current = value;
    setInterimText(value);
  }, []);

  const start = useCallback(() => {
    shouldRunRef.current = true;

    if (!recognitionRef.current) {
      const Ctor = getSpeechRecognitionCtor();
      if (!Ctor) {
        console.error('[webspeech] SpeechRecognition is not available in this browser.');
        setStatus('error');
        setLastError('SpeechRecognition not supported in this browser');
        return;
      }

      const recognition = new Ctor();
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.lang = RECOGNITION_LANG;

      recognition.onresult = (event) => {
        // event.results holds every result for this recognition SESSION;
        // resultIndex is where the new ones start. Only walking from there
        // means nothing gets double-counted on repeat onresult calls
        // within one session. Restarts (a new session) are handled
        // separately — finalTextRef persists across them untouched, so a
        // restart never loses or duplicates already-accumulated text.
        let interim = '';
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const result = event.results[i];
          const text = result[0]?.transcript ?? '';
          if (result.isFinal) {
            finalTextRef.current = `${finalTextRef.current} ${text}`.trim();
          } else {
            interim += text;
          }
        }
        setInterim(interim);
      };

      recognition.onend = () => {
        recognitionRef.current = null;
        if (!shouldRunRef.current) {
          setStatus('idle');
          return;
        }
        // Quirk: Chrome stops recognition after a period of silence even
        // with continuous=true. This is routine, expected behavior, not a
        // failure — log it visibly and restart.
        console.warn('[webspeech] recognition stopped (silence timeout) — restarting');
        setStatus('restarting');
        start();
      };

      recognition.onerror = (event) => {
        if (event.error === 'no-speech') {
          return; // routine — happens on every normal pause, not worth logging
        }
        if (event.error === 'network') {
          console.error(
            "[webspeech] network error — Chrome's recognizer needs internet even though " +
              'it runs client-side. It will retry when onend fires.',
          );
        } else {
          console.error('[webspeech] recognition error:', event.error);
        }
        setStatus('error');
        setLastError(event.error);
        // onend fires shortly after onerror in Chrome's implementation,
        // which is what actually triggers the restart above.
      };

      recognitionRef.current = recognition;
    }

    try {
      recognitionRef.current.start();
      setStatus('listening');
    } catch (err) {
      // InvalidStateError means it's already running — harmless.
      if (err?.name !== 'InvalidStateError') {
        console.error('[webspeech] failed to start recognition:', err);
        setStatus('error');
        setLastError(err?.message ?? String(err));
      }
    }
  }, [setInterim]);

  const stop = useCallback(() => {
    shouldRunRef.current = false;
    recognitionRef.current?.stop();
    recognitionRef.current = null;
    setStatus('idle');
    finalTextRef.current = '';
    setInterim('');
  }, [setInterim]);

  // Called on Silero speech-start. Clears the accumulator WITHOUT stopping
  // recognition — Web Speech keeps running continuously for the whole
  // session. This exists so stray text picked up during the gap between
  // utterances (Web Speech's own pickup can be more sensitive than
  // Silero's) can't leak into the next segment.
  const reset = useCallback(() => {
    finalTextRef.current = '';
    setInterim('');
  }, [setInterim]);

  // Called on Silero speech-end — the ONLY place a turn boundary is
  // decided. Returns a Promise: waits FINAL_RESULT_GRACE_MS to give Chrome
  // a chance to deliver a pending final result for the tail of what was
  // just said (recognition has its own processing latency, separate from
  // its endpointing — Silero's speech-end firing doesn't mean Web Speech
  // has caught up yet). Always resolves with final text plus whatever's
  // still interim after that wait — never just final alone, so a genuinely
  // slow recognizer degrades to "send the interim guess" instead of
  // silently dropping the tail.
  const takeFinalText = useCallback(() => {
    return new Promise((resolve) => {
      setTimeout(() => {
        const finalText = finalTextRef.current.trim();
        const interimSnapshot = interimTextRef.current.trim();
        const text = `${finalText} ${interimSnapshot}`.trim();
        finalTextRef.current = '';
        setInterim('');
        resolve(text);
      }, FINAL_RESULT_GRACE_MS);
    });
  }, [setInterim]);

  return { start, stop, reset, takeFinalText, interimText, status, lastError };
}
