import { useCallback, useRef, useState } from 'react';
import { useAudioSession } from './audio/useAudioSession';
import { useVad } from './vad/useVad';
import './App.css';

const WS_URL = 'ws://localhost:8000/ws/audio';
const MAX_TURNS = 50;

const STATUS_LABEL = {
  idle: 'Disconnected',
  connecting: 'Connecting…',
  connected: 'Connected',
  error: 'Error — check mic permission and that the backend is running',
};

const EVENT_LABEL = {
  'speech-start': 'Speech start',
  'speech-end': 'Speech end',
  'blip-ignored': 'Blip ignored',
  interrupt: 'Interrupted',
};

function formatClockTime(ms) {
  const d = new Date(ms);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  const mmm = String(d.getMilliseconds()).padStart(3, '0');
  return `${hh}:${mm}:${ss}.${mmm}`;
}

function makeTurnId() {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

// speechEndedAt anchors the "total" HUD column: it's the client's own VAD
// speech-end timestamp, compared later against when this turn's first audio
// byte is received — see handleMessage's tts-chunk/sentenceIndex===0 case.
function makeTurn(turnId, segment) {
  return {
    turnId,
    segmentMs: segment.durationMs,
    speechEndedAt: segment.endedAt,
    transcript: null,
    sttMs: null,
    sttProvider: null,
    reply: '',
    llmMs: null,
    ttsMs: null,
    totalMs: null,
    error: null,
    errorStage: null, // 'stt' | 'llm'
  };
}

function App() {
  const meterRef = useRef(null);
  const [turns, setTurns] = useState([]);

  // Level updates arrive ~25 times/sec from the worklet. Writing straight to
  // the DOM here avoids re-rendering the whole component at that rate.
  const handleLevel = useCallback((rms) => {
    const bar = meterRef.current;
    if (!bar) return;
    const pct = Math.min(1, rms * 4) * 100; // scale up: raw mic RMS is quiet
    bar.style.width = `${pct}%`;
  }, []);

  // useVad needs to send finished segments to the WebSocket and trigger
  // barge-in on the WebSocket hook, and the WebSocket hook needs to hand VAD
  // frames to useVad and read its assistant-speaking state — a genuine
  // circular dependency between the two hooks (each needs something the
  // other produces). Broken with refs: handleSegment/handleBargeIn stay
  // referentially stable (empty deps) and always call whatever `audio`/`vad`
  // currently are via these refs, kept current below every render.
  // assistantSpeakingRef is a plain ref created here (not by either hook)
  // for the same reason — useAudioSession writes to it, useVad reads it
  // every frame, and neither can depend on the other's return value to get it.
  const audioRef = useRef(null);
  const vadRef = useRef(null);
  const assistantSpeakingRef = useRef(false);

  const handleSegment = useCallback((segment) => {
    const turnId = makeTurnId();
    setTurns((prev) => [makeTurn(turnId, segment), ...prev].slice(0, MAX_TURNS));
    audioRef.current?.sendSegment(turnId, segment);
  }, []);

  // Fires the instant useVad detects a speech-start while assistant audio is
  // playing (already past the elevated 0.7 threshold by that point — see
  // speechStateMachine.js). interruptPlayback() itself enforces stop-before-
  // cancel ordering; this callback's only job is to also log the outcome.
  const handleBargeIn = useCallback(() => {
    // TEMPORARY diagnostic logging — barge-in investigation.
    // eslint-disable-next-line no-console
    console.log('[barge-in] App.handleBargeIn() called. audioRef.current=%s', audioRef.current ? 'present' : 'MISSING');
    const result = audioRef.current?.interruptPlayback();
    if (result?.turnId) {
      vadRef.current?.logInterrupt(result);
    }
  }, []);

  // One turn produces a sequence of server messages: transcript (or
  // transcript-error), then one tts-chunk per sentence as it's synthesized,
  // then tts-done (or llm-error). All update the same turn by turnId.
  const handleMessage = useCallback((message) => {
    setTurns((prev) =>
      prev.map((t) => {
        if (t.turnId !== message.turnId) return t;

        switch (message.type) {
          case 'transcript':
            return {
              ...t,
              transcript: message.text,
              sttMs: message.sttMs,
              sttProvider: message.provider,
            };
          case 'transcript-error':
            return { ...t, error: message.error, errorStage: 'stt', sttProvider: message.provider };
          case 'tts-chunk': {
            const next = {
              ...t,
              reply: t.reply ? `${t.reply} ${message.text}` : message.text,
            };
            if (message.sentenceIndex === 0) {
              next.llmMs = message.llmMs;
              next.ttsMs = message.ttsMs;
              // Both timestamps are client clocks (VAD speech-end and this
              // message's arrival), so this needs no server round-trip and
              // no clock-sync assumptions beyond "same machine".
              next.totalMs = message.receivedAt - t.speechEndedAt;
            }
            return next;
          }
          case 'llm-error':
            return { ...t, error: message.error, errorStage: 'llm', llmProvider: message.provider };
          default:
            return t;
        }
      }),
    );
  }, []);

  const vad = useVad(handleSegment, handleBargeIn, assistantSpeakingRef);
  const audio = useAudioSession(
    WS_URL,
    handleLevel,
    vad.pushFrame,
    handleMessage,
    assistantSpeakingRef,
  );
  audioRef.current = audio;
  vadRef.current = vad;

  const isConnected = audio.status === 'connected' || audio.status === 'connecting';

  const handleDisconnect = () => {
    audio.disconnect();
    vad.reset();
  };

  return (
    <section id="center">
      <h1>EchoLens</h1>
      <p>Phase 5: barge-in — interrupt the assistant and it stops instantly.</p>

      <button
        type="button"
        className="counter"
        onClick={isConnected ? handleDisconnect : audio.connect}
      >
        {isConnected ? 'Disconnect' : 'Connect'}
      </button>

      <p className={`status status-${audio.status}`}>{STATUS_LABEL[audio.status]}</p>

      <div className="row">
        <span className="row-label">Input level</span>
        <div className="meter">
          <div className="meter-fill" ref={meterRef} />
        </div>
      </div>

      <div className={`speaking-indicator ${vad.isSpeaking ? 'is-speaking' : ''}`}>
        <span className="dot" />
        {vad.isSpeaking ? 'Speaking' : 'Not speaking'}
      </div>

      <div className={`speaking-indicator assistant ${audio.assistantSpeaking ? 'is-speaking' : ''}`}>
        <span className="dot" />
        {audio.assistantSpeaking ? 'Assistant speaking' : 'Assistant idle'}
      </div>

      <div className="row">
        <span className="row-label">VAD probability</span>
        <div className="meter">
          <div className="meter-fill vad-fill" ref={vad.probabilityBarRef} />
        </div>
      </div>

      <div className="turns">
        <h2>Conversation</h2>
        <ul>
          {turns.length === 0 && <li className="empty">No turns yet</li>}
          {turns.map((t) => (
            <li key={t.turnId} className={t.error ? 'turn-error' : ''}>
              <p className="turn-text">
                {t.error && t.errorStage === 'stt' && `⚠ ${t.sttProvider ?? 'stt'} failed: ${t.error}`}
                {t.error && t.errorStage === 'llm' && `⚠ ${t.llmProvider ?? 'llm'} failed: ${t.error}`}
                {!t.error && (t.transcript ?? '…transcribing')}
              </p>
              {!t.error && t.reply && <p className="turn-reply">{t.reply}</p>}
              <p className="turn-hud">
                <span>segment {t.segmentMs}ms</span>
                <span>
                  stt {t.sttMs ?? '—'}ms{t.sttProvider ? ` (${t.sttProvider})` : ''}
                </span>
                <span>llm {t.llmMs ?? '—'}ms</span>
                <span>tts {t.ttsMs ?? '—'}ms</span>
                <span className="turn-total">total {t.totalMs ?? '—'}ms</span>
              </p>
            </li>
          ))}
        </ul>
      </div>

      <div className="event-log">
        <h2>Speech events</h2>
        <ul>
          {vad.events.length === 0 && <li className="empty">No events yet</li>}
          {vad.events.map((e) => (
            <li key={`${e.type}-${e.at}`} className={`event-${e.type}`}>
              <span className="event-time">{formatClockTime(e.at)}</span>
              <span className="event-type">{EVENT_LABEL[e.type]}</span>
              {'duration' in e && <span className="event-duration">{e.duration}ms</span>}
              {e.type === 'interrupt' && (
                <span className="event-duration">
                  turn {e.turnId?.slice(-8)} at {e.elapsedMs ?? '?'}ms
                </span>
              )}
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}

export default App;
