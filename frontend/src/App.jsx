import { useCallback, useEffect, useRef, useState } from 'react';
import { useAudioSession } from './audio/useAudioSession';
import { useWebSpeech } from './stt/useWebSpeech';
import { useVad } from './vad/useVad';
import './App.css';

const WS_URL = import.meta.env.VITE_WS_URL || 'ws://localhost:8001/ws/audio';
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

// Simple hand-drawn line icons (no icon library dependency) — stroke uses
// currentColor so App.css controls tint per orb state.
function MicIcon(props) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" {...props}>
      <rect x="9" y="2" width="6" height="12" rx="3" />
      <path d="M5 10v1a7 7 0 0 0 14 0v-1" />
      <line x1="12" y1="18" x2="12" y2="22" />
      <line x1="8" y1="22" x2="16" y2="22" />
    </svg>
  );
}

function SpeakerIcon(props) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" {...props}>
      <path d="M4 9v6h4l5 4V5L8 9H4z" />
      <path d="M16.5 8.5a5 5 0 0 1 0 7" />
      <path d="M19.5 6a9 9 0 0 1 0 12" />
    </svg>
  );
}

function CaretIcon(props) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" {...props}>
      <path d="M6 9l6 6 6-6" />
    </svg>
  );
}

function SunIcon(props) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" {...props}>
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2.5M12 19.5V22M4.9 4.9l1.8 1.8M17.3 17.3l1.8 1.8M2 12h2.5M19.5 12H22M4.9 19.1l1.8-1.8M17.3 6.7l1.8-1.8" />
    </svg>
  );
}

function MoonIcon(props) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" {...props}>
      <path d="M20 14.3A8 8 0 1 1 9.7 4a6.4 6.4 0 0 0 10.3 10.3z" />
    </svg>
  );
}

function App() {
  const meterRef = useRef(null);
  const [turns, setTurns] = useState([]);
  const [devMode, setDevMode] = useState(false);
  // Session-only, not persisted (no localStorage) — defaults fresh to dark
  // every load. Applied via a data-theme attribute on <html>, which index.css
  // keys its light-theme variable overrides off of: every color in this app
  // is a var(--...), so flipping one attribute repaints the whole page in a
  // single frame — no flash, no per-component theme logic needed anywhere else.
  const [theme, setTheme] = useState('dark');
  useEffect(() => {
    const root = document.documentElement;
    // A plain attribute flip alone isn't quite instant: several elements
    // (the orb especially) have their own transition on background/
    // box-shadow/border-color for STATE changes like idle -> listening, and
    // a CSS transition fires on ANY change to a property's computed value —
    // theme-caused or not. Without this, those same transitions would
    // quietly cross-fade the theme swap over their state-change duration
    // instead of cutting instantly. .theme-switching (index.css) forces
    // transition: none for one frame; the double rAF waits for that frame
    // to actually paint before re-enabling transitions.
    root.classList.add('theme-switching');
    root.dataset.theme = theme;
    const raf1 = requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        root.classList.remove('theme-switching');
      });
    });
    return () => cancelAnimationFrame(raf1);
  }, [theme]);
  // Which STT backend the server is actually running — announced once via
  // the "ready" message right after connecting (see handleMessage). Drives
  // whether Web Speech runs client-side and whether its panel is shown.
  const [sttProvider, setSttProvider] = useState(null);
  // Every Piper voice the server has loaded (and already warmed up — see
  // backend/tts/piper_tts.py), and which one is currently selected. Voice
  // choice lives entirely client-side and rides along with each turn (see
  // handleSegment) — the server keeps no memory of "the current voice".
  const [voices, setVoices] = useState([]);
  const [selectedVoiceId, setSelectedVoiceId] = useState(null);
  const [voiceMenuOpen, setVoiceMenuOpen] = useState(false);

  // The big animated icon reads audio levels directly off the DOM via this
  // ref (see handleLevel/handlePlaybackLevel below), not React state — same
  // reasoning as the dev-mode meter bars: level updates arrive ~25 times/sec
  // and a re-render on every one would be wasteful and laggy.
  const orbRef = useRef(null);
  // Mirrors the orb's current state (see iconState below) so the two level
  // callbacks — which fire continuously regardless of which one is
  // "current" — only apply the reading that's actually relevant. Without
  // this, background mic noise would jitter the speaker icon while the
  // assistant talks, and vice versa.
  const orbStateRef = useRef('idle');

  // Level updates arrive ~25 times/sec from the worklet. Writing straight to
  // the DOM here avoids re-rendering the whole component at that rate.
  const handleLevel = useCallback((rms) => {
    const level = Math.min(1, rms * 4); // raw mic RMS is quiet; scale up
    if (meterRef.current) meterRef.current.style.width = `${level * 100}%`;
    if (orbStateRef.current === 'listening' && orbRef.current) {
      orbRef.current.style.setProperty('--level', String(level));
    }
  }, []);

  // Same idea, driven by the ACTUAL playback waveform (see
  // playback-processor.js) rather than a fake loop — this is what makes the
  // speaker icon's animation real.
  const handlePlaybackLevel = useCallback((rms) => {
    const level = Math.min(1, rms * 5);
    if (orbStateRef.current === 'speaking' && orbRef.current) {
      orbRef.current.style.setProperty('--level', String(level));
    }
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
  // webSpeechRef is the same pattern again: handleSegment/handleSpeechStart/
  // handleMessage below need to call it from stable, empty-deps callbacks,
  // so the returned object (a fresh literal every render) can't be a
  // dependency directly.
  const audioRef = useRef(null);
  const vadRef = useRef(null);
  const webSpeechRef = useRef(null);
  const assistantSpeakingRef = useRef(false);
  // Mirror the sttProvider/selectedVoiceId state above for the same reason
  // — kept current alongside them every render, down by the other ref
  // assignments below.
  const sttProviderRef = useRef(null);
  const selectedVoiceIdRef = useRef(null);

  const handleSegment = useCallback(async (segment) => {
    const turnId = makeTurnId();
    setTurns((prev) => [...prev, makeTurn(turnId, segment)].slice(-MAX_TURNS));
    const voiceId = selectedVoiceIdRef.current;

    if (sttProviderRef.current === 'webspeech') {
      // Silero just confirmed speech-end — THIS is the only trigger.
      // takeFinalText() waits a short grace period for Chrome to deliver a
      // pending final result before resolving — see useWebSpeech.js — so
      // this is async; useVad doesn't await onSegment, so that's fine.
      const text = (await webSpeechRef.current?.takeFinalText()) ?? '';
      audioRef.current?.sendTextSegment(turnId, text, segment, voiceId);
    } else {
      audioRef.current?.sendSegment(turnId, segment, voiceId);
    }
  }, []);

  // Silero speech-start. Resets Web Speech's accumulator so stray text
  // picked up during the gap between utterances (its own pickup can be
  // more sensitive than Silero's) can't leak into the next segment. Cheap
  // no-op when webspeech isn't the active provider.
  const handleSpeechStart = useCallback(() => {
    webSpeechRef.current?.reset();
  }, []);

  // Fires the instant useVad detects a speech-start while assistant audio is
  // playing (already past the elevated 0.7 threshold by that point — see
  // speechStateMachine.js). interruptPlayback() itself enforces stop-before-
  // cancel ordering; this callback's only job is to also log the outcome.
  const handleBargeIn = useCallback(() => {
    const result = audioRef.current?.interruptPlayback();
    if (result?.turnId) {
      vadRef.current?.logInterrupt(result);
    }
  }, []);

  // One turn produces a sequence of server messages: transcript (or
  // transcript-error), then one tts-chunk per sentence as it's synthesized,
  // then tts-done (or llm-error). All update the same turn by turnId. The
  // one exception is "ready", sent once right after connecting — it has no
  // turnId, it's connection-level, so it's handled before the turns lookup.
  const handleMessage = useCallback((message) => {
    if (message.type === 'ready') {
      setSttProvider(message.sttProvider);
      setVoices(message.voices ?? []);
      setSelectedVoiceId((prev) => {
        // Keep an existing choice if it's still offered (e.g. reconnecting
        // to the same server); otherwise fall back to its default.
        if (prev && message.voices?.some((v) => v.id === prev)) return prev;
        return message.defaultVoiceId ?? message.voices?.[0]?.id ?? null;
      });
      if (message.sttProvider === 'webspeech') {
        webSpeechRef.current?.start();
      }
      return;
    }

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
            return {
              ...t,
              error: message.error,
              errorStage: 'stt',
              sttProvider: message.provider,
            };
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

  // Web Speech only ever accumulates text — Silero VAD's speech-start/
  // speech-end (handleSpeechStart/handleSegment above) are the only things
  // that reset or consume it. See useWebSpeech.js's docstring for why (its
  // own endpointing must never be allowed to decide a turn is over).
  const webSpeech = useWebSpeech();
  const vad = useVad(handleSegment, handleBargeIn, assistantSpeakingRef, handleSpeechStart);
  const audio = useAudioSession(
    WS_URL,
    handleLevel,
    handlePlaybackLevel,
    vad.pushFrame,
    handleMessage,
    assistantSpeakingRef,
  );
  audioRef.current = audio;
  vadRef.current = vad;
  webSpeechRef.current = webSpeech;
  sttProviderRef.current = sttProvider;
  selectedVoiceIdRef.current = selectedVoiceId;

  const isConnected = audio.status === 'connected' || audio.status === 'connecting';

  // The most recently started turn, if any — used only to detect the gap
  // between "user finished speaking" and "assistant started replying" for
  // the orb's status text (turns is append-ordered, see handleSegment).
  const latestTurn = turns.length > 0 ? turns[turns.length - 1] : null;
  const isThinking = Boolean(
    isConnected &&
      !vad.isSpeaking &&
      !audio.assistantSpeaking &&
      latestTurn &&
      latestTurn.transcript &&
      !latestTurn.reply &&
      !latestTurn.error,
  );

  const orbState = !isConnected
    ? 'idle'
    : vad.isSpeaking
      ? 'listening'
      : audio.assistantSpeaking
        ? 'speaking'
        : 'idle';
  orbStateRef.current = orbState;

  const orbStatusText = !isConnected
    ? audio.status === 'connecting'
      ? 'Connecting…'
      : audio.status === 'error'
        ? 'Something went wrong'
        : 'Tap to start'
    : orbState === 'listening'
      ? 'Listening…'
      : orbState === 'speaking'
        ? 'Speaking…'
        : isThinking
          ? 'Thinking…'
          : 'Listening for you';

  const handleDisconnect = () => {
    audio.disconnect();
    vad.reset();
    webSpeech.stop();
    setSttProvider(null);
  };

  // Keeps the conversation scrolled to the newest message as turns arrive
  // or stream in more reply text, without needing a re-render just for that.
  const conversationRef = useRef(null);
  useEffect(() => {
    const el = conversationRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [turns]);

  const selectedVoice = voices.find((v) => v.id === selectedVoiceId) ?? null;

  // Custom dropdown (not a native <select>) because a friendly name plus
  // accent/gender as a visually distinct secondary line isn't something
  // <option> can render — it's plain text only. Closes on an outside click
  // or Escape; only listens while actually open.
  const voicePickerRef = useRef(null);
  useEffect(() => {
    if (!voiceMenuOpen) return;
    const handleClickOutside = (e) => {
      if (voicePickerRef.current && !voicePickerRef.current.contains(e.target)) {
        setVoiceMenuOpen(false);
      }
    };
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') setVoiceMenuOpen(false);
    };
    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [voiceMenuOpen]);

  return (
    <>
      <header className="app-header">
        <span className="app-title">EchoLens</span>
        <div className="app-controls">
          {voices.length > 0 && (
            <div className="voice-picker" ref={voicePickerRef}>
              <button
                type="button"
                className="voice-picker-trigger"
                onClick={() => setVoiceMenuOpen((open) => !open)}
                aria-haspopup="listbox"
                aria-expanded={voiceMenuOpen}
              >
                <span>Voice: {selectedVoice?.name ?? '—'}</span>
                <CaretIcon className="voice-picker-chevron" />
              </button>
              {voiceMenuOpen && (
                <ul className="voice-menu" role="listbox">
                  {voices.map((v) => (
                    <li key={v.id}>
                      <button
                        type="button"
                        className={`voice-option ${v.id === selectedVoiceId ? 'is-selected' : ''}`}
                        role="option"
                        aria-selected={v.id === selectedVoiceId}
                        onClick={() => {
                          setSelectedVoiceId(v.id);
                          setVoiceMenuOpen(false);
                        }}
                      >
                        <span className="voice-option-name">{v.name}</span>
                        <span className="voice-option-meta">
                          {[v.accent, v.gender].filter(Boolean).join(' · ')}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
          <button
            type="button"
            className="theme-toggle"
            onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
            aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
            title={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
          >
            {theme === 'dark' ? <SunIcon /> : <MoonIcon />}
          </button>
          <label className="dev-toggle">
            <input type="checkbox" checked={devMode} onChange={(e) => setDevMode(e.target.checked)} />
            <span>Developer</span>
          </label>
        </div>
      </header>

      <section className="stage">
        <div ref={orbRef} className={`orb orb-${orbState}`}>
          <div className="orb-icon icon-mic">
            <MicIcon />
          </div>
          <div className="orb-icon icon-speaker">
            <SpeakerIcon />
          </div>
        </div>

        <p className={`orb-status orb-status-${orbState}`}>{orbStatusText}</p>

        {!isConnected ? (
          <button type="button" className="cta-primary" onClick={audio.connect} disabled={audio.status === 'connecting'}>
            {audio.status === 'connecting' ? 'Connecting…' : 'Start talking'}
          </button>
        ) : (
          <button type="button" className="cta-secondary" onClick={handleDisconnect}>
            End conversation
          </button>
        )}

        {audio.status === 'error' && (
          <p className="error-banner">
            Couldn&apos;t connect — check your microphone permission and that the backend is running.
          </p>
        )}
      </section>

      <div className="conversation" ref={conversationRef}>
        {turns.length === 0 && <p className="conversation-empty">Your conversation will appear here.</p>}
        {turns.map((t) => (
          <div key={t.turnId} className="turn">
            {t.error ? (
              <div className="message message-error">
                {t.errorStage === 'stt'
                  ? `${t.sttProvider ?? 'Transcription'} failed: ${t.error}`
                  : `${t.llmProvider ?? 'Assistant'} failed: ${t.error}`}
              </div>
            ) : (
              <>
                <div className="message message-user">{t.transcript ?? '…'}</div>
                {t.reply && <div className="message message-assistant">{t.reply}</div>}
              </>
            )}
            {devMode && (
              <p className="turn-hud">
                <span>segment {t.segmentMs}ms</span>
                <span>
                  stt {t.sttMs ?? '—'}ms{t.sttProvider ? ` (${t.sttProvider})` : ''}
                </span>
                <span>llm {t.llmMs ?? '—'}ms</span>
                <span>tts {t.ttsMs ?? '—'}ms</span>
                <span className="turn-total">total {t.totalMs ?? '—'}ms</span>
              </p>
            )}
          </div>
        ))}
      </div>

      {devMode && (
        <div className="dev-panel">
          <h2>Developer</h2>

          <p className={`status status-${audio.status}`}>{STATUS_LABEL[audio.status]}</p>

          <div className="row">
            <span className="row-label">Input level</span>
            <div className="meter">
              <div className="meter-fill" ref={meterRef} />
            </div>
          </div>

          <div className="row">
            <span className="row-label">VAD probability</span>
            <div className="meter">
              <div className="meter-fill vad-fill" ref={vad.probabilityBarRef} />
            </div>
          </div>

          {sttProvider === 'webspeech' && (
            <div className="webspeech-panel">
              <p className={`webspeech-status webspeech-status-${webSpeech.status}`}>
                Web Speech: {webSpeech.status}
                {webSpeech.lastError ? ` — ${webSpeech.lastError}` : ''}
              </p>
              <p className="webspeech-interim">{webSpeech.interimText || '…'}</p>
            </div>
          )}

          <div className="event-log">
            <h3>Speech events</h3>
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
        </div>
      )}
    </>
  );
}

export default App;
