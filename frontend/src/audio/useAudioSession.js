import { useCallback, useRef, useState } from 'react';

const SAMPLE_RATE = 16000;

/**
 * Phase 4: mic -> capture worklet -> VAD (elsewhere) -> WebSocket, one
 * complete speech segment at a time -> server transcribes, replies via LLM,
 * and streams back synthesized speech sentence by sentence -> playback
 * worklet -> speakers.
 *
 * `onLevel(rms)` ~25 times/sec, for the input meter.
 * `onVadFrame(float32Frame)` once per 512-sample (32ms) chunk, for the VAD engine.
 * `onMessage(message)` once per server JSON message:
 *   { type: 'transcript', turnId, text, sttMs, segmentMs, provider }
 *   { type: 'transcript-error', turnId, provider, error }
 *   { type: 'tts-chunk', turnId, sentenceIndex, text, receivedAt, llmMs?, ttsMs? }
 *     — audio for this chunk has already been queued for playback by the
 *     time this fires; llmMs/ttsMs are only present on sentenceIndex 0.
 *   { type: 'tts-done', turnId }
 *   { type: 'llm-error', turnId, provider, error }
 * The server never silently falls back to a different provider on failure,
 * so the error cases are real outcomes the caller needs to render.
 */
export function useAudioSession(wsUrl, onLevel, onVadFrame, onMessage) {
  const [status, setStatus] = useState('idle'); // idle | connecting | connected | error

  const audioCtxRef = useRef(null);
  const streamRef = useRef(null);
  const socketRef = useRef(null);

  const disconnect = useCallback(() => {
    socketRef.current?.close();
    socketRef.current = null;

    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;

    audioCtxRef.current?.close();
    audioCtxRef.current = null;

    onLevel?.(0);
    setStatus('idle');
  }, [onLevel]);

  const connect = useCallback(async () => {
    setStatus('connecting');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      streamRef.current = stream;

      // Asking for sampleRate: 16000 up front means the browser resamples
      // the mic signal for us — no manual resampling needed in the worklet.
      // The server resamples its TTS output to the same rate, so this one
      // context serves capture and playback both.
      const audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE });
      audioCtxRef.current = audioCtx;

      await Promise.all([
        audioCtx.audioWorklet.addModule(
          new URL('../worklets/capture-processor.js', import.meta.url),
        ),
        audioCtx.audioWorklet.addModule(
          new URL('../worklets/playback-processor.js', import.meta.url),
        ),
      ]);

      const source = audioCtx.createMediaStreamSource(stream);
      const captureNode = new AudioWorkletNode(audioCtx, 'capture-processor');

      // The capture node has nothing meaningful to output, but Chrome only
      // keeps a worklet's process() running while it's reachable from the
      // destination. Route it through a silent gain instead of leaving it
      // unconnected, so it keeps processing without anything audible.
      const silentGain = audioCtx.createGain();
      silentGain.gain.value = 0;
      source.connect(captureNode).connect(silentGain).connect(audioCtx.destination);

      const playbackNode = new AudioWorkletNode(audioCtx, 'playback-processor', {
        outputChannelCount: [1],
      });
      playbackNode.connect(audioCtx.destination);

      const socket = new WebSocket(wsUrl);
      socket.binaryType = 'arraybuffer';
      socketRef.current = socket;

      // Each tts-chunk JSON header is immediately followed by one binary
      // message: that sentence's audio. Hold the header until its audio
      // arrives, then hand both off together.
      let pendingChunkHeader = null;

      socket.onopen = () => setStatus('connected');
      socket.onclose = () => setStatus('idle');
      socket.onerror = () => setStatus('error');
      socket.onmessage = (event) => {
        if (typeof event.data === 'string') {
          const message = JSON.parse(event.data);
          if (message.type === 'tts-chunk') {
            pendingChunkHeader = message;
            return;
          }
          onMessage?.(message);
          return;
        }

        // Binary: audio for the most recently received tts-chunk header.
        // Transfer ownership into the worklet thread instead of copying.
        playbackNode.port.postMessage(event.data, [event.data]);
        if (pendingChunkHeader) {
          onMessage?.({ ...pendingChunkHeader, receivedAt: Date.now() });
          pendingChunkHeader = null;
        }
      };

      captureNode.port.onmessage = (event) => {
        const message = event.data;
        if (message.type === 'level') {
          onLevel?.(message.value);
        } else if (message.type === 'vad-frame') {
          onVadFrame?.(new Float32Array(message.samples));
        }
      };
    } catch (err) {
      console.error('Failed to start audio session:', err);
      disconnect();
      setStatus('error');
    }
  }, [wsUrl, onLevel, onVadFrame, onMessage, disconnect]);

  // Sends one complete VAD segment: a JSON header naming its boundaries,
  // immediately followed by the raw PCM16 bytes. WebSocket delivery is
  // ordered, so the server can just read them as a pair.
  const sendSegment = useCallback((turnId, segment) => {
    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN) return;

    socket.send(
      JSON.stringify({
        type: 'segment',
        turnId,
        startedAt: segment.startedAt,
        endedAt: segment.endedAt,
        durationMs: segment.durationMs,
      }),
    );
    socket.send(segment.pcm16.buffer);
  }, []);

  return { status, connect, disconnect, sendSegment };
}
