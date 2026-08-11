import { useCallback, useRef } from 'react';
import { useAudioLoopback } from './audio/useAudioLoopback';
import './App.css';

const WS_URL = 'ws://localhost:8000/ws/audio';

const STATUS_LABEL = {
  idle: 'Disconnected',
  connecting: 'Connecting…',
  connected: 'Connected',
  error: 'Error — check mic permission and that the backend is running',
};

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

  const { status, connect, disconnect } = useAudioLoopback(WS_URL, handleLevel);

  const isConnected = status === 'connected' || status === 'connecting';

  return (
    <section id="center">
      <h1>Audio Loopback</h1>
      <p>Phase 1: mic → server → speakers, no AI in the loop yet.</p>

      <button
        type="button"
        className="counter"
        onClick={isConnected ? disconnect : connect}
      >
        {isConnected ? 'Disconnect' : 'Connect'}
      </button>

      <p className={`status status-${status}`}>{STATUS_LABEL[status]}</p>

      <div className="meter">
        <div className="meter-fill" ref={meterRef} />
      </div>
    </section>
  );
}

export default App;
