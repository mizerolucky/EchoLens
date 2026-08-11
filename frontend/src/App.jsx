import { useCallback, useRef } from 'react';
import { useAudioLoopback } from './audio/useAudioLoopback';
import { useVad } from './vad/useVad';
import './App.css';

const WS_URL = 'ws://localhost:8000/ws/audio';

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
};

function formatClockTime(ms) {
  const d = new Date(ms);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  const mmm = String(d.getMilliseconds()).padStart(3, '0');
  return `${hh}:${mm}:${ss}.${mmm}`;
}

function App() {
  const meterRef = useRef(null);

  // Level updates arrive ~25 times/sec from the worklet. Writing straight to
  // the DOM here avoids re-rendering the whole component at that rate.
  const handleLevel = useCallback((rms) => {
    const bar = meterRef.current;
    if (!bar) return;
    const pct = Math.min(1, rms * 4) * 100; // scale up: raw mic RMS is quiet
    bar.style.width = `${pct}%`;
  }, []);

  const vad = useVad();
  const { status, connect, disconnect } = useAudioLoopback(WS_URL, handleLevel, vad.pushFrame);

  const isConnected = status === 'connected' || status === 'connecting';

  const handleDisconnect = () => {
    disconnect();
    vad.reset();
  };

  return (
    <section id="center">
      <h1>Audio Loopback + VAD</h1>
      <p>Phase 2: mic → server → speakers, plus client-side speech detection.</p>

      <button
        type="button"
        className="counter"
        onClick={isConnected ? handleDisconnect : connect}
      >
        {isConnected ? 'Disconnect' : 'Connect'}
      </button>

      <p className={`status status-${status}`}>{STATUS_LABEL[status]}</p>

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

      <div className="row">
        <span className="row-label">VAD probability</span>
        <div className="meter">
          <div className="meter-fill vad-fill" ref={vad.probabilityBarRef} />
        </div>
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
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}

export default App;
