import { useCallback, useRef, useState } from 'react';
import { createSileroVad } from './silero';
import { createSpeechStateMachine } from './speechStateMachine';

const MAX_LOG_ENTRIES = 50;

/**
 * Feeds 512-sample frames (from the capture worklet) through the Silero VAD
 * engine and the speech state machine, in order. Frames are queued and
 * drained one at a time — never run concurrently, since the engine's
 * recurrent state depends on strict ordering.
 *
 * The live probability is written straight to a DOM node via probabilityBarRef
 * instead of React state, since it updates ~31 times/sec (same reasoning as
 * the input level meter in phase 1). isSpeaking and the event log change
 * rarely enough that React state is fine for them.
 */
export function useVad() {
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [events, setEvents] = useState([]);
  const probabilityBarRef = useRef(null);

  const vadRef = useRef(null); // lazy Silero engine instance
  const machineRef = useRef(createSpeechStateMachine());
  const queueRef = useRef([]);
  const drainingRef = useRef(false);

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

        const event = machineRef.current.update(probability, Date.now());
        if (event) {
          setIsSpeaking(event.type === 'speech-start');
          setEvents((prev) => [event, ...prev].slice(0, MAX_LOG_ENTRIES));
        }
      }
    } finally {
      drainingRef.current = false;
    }
  }, [getVad]);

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
    setIsSpeaking(false);
    setEvents([]);
    const bar = probabilityBarRef.current;
    if (bar) bar.style.width = '0%';
  }, []);

  return { isSpeaking, events, pushFrame, probabilityBarRef, reset };
}
