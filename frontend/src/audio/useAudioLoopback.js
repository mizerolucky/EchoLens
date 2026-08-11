import { useCallback, useRef, useState } from 'react';

const SAMPLE_RATE = 16000;

/**
 * Phase 1 audio loopback: mic -> capture worklet -> WebSocket -> server
 * echoes the bytes back -> playback worklet -> speakers.
 *
 * `onLevel(rms)` is called ~25 times/sec with the raw input RMS (0..1) so the
 * caller can drive a meter without routing it through React state.
 *
 * `onVadFrame(float32Frame)` is called once per 512-sample (32ms) chunk —
 * phase 2 hangs the VAD engine off this. Purely additive: the loopback path
 * itself doesn't change.
 */
export function useAudioLoopback(wsUrl, onLevel, onVadFrame) {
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
      // the mic signal for us. Everything inside this context — capture and
      // playback alike — runs at 16kHz, so no manual resampling is needed
      // anywhere in the worklets.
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

      socket.onopen = () => setStatus('connected');
      socket.onclose = () => setStatus('idle');
      socket.onerror = () => setStatus('error');
      socket.onmessage = (event) => {
        // Transfer ownership of the buffer into the worklet thread instead
        // of copying it.
        playbackNode.port.postMessage(event.data, [event.data]);
      };

      captureNode.port.onmessage = (event) => {
        const message = event.data;
        if (message.type === 'chunk') {
          if (socket.readyState === WebSocket.OPEN) {
            socket.send(message.buffer);
          }
        } else if (message.type === 'level') {
          onLevel?.(message.value);
        } else if (message.type === 'vad-frame') {
          onVadFrame?.(new Float32Array(message.samples));
        }
      };
    } catch (err) {
      console.error('Failed to start audio loopback:', err);
      disconnect();
      setStatus('error');
    }
  }, [wsUrl, onLevel, onVadFrame, disconnect]);

  return { status, connect, disconnect };
}
