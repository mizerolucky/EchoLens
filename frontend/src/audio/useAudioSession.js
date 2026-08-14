import { useCallback, useRef, useState } from 'react';

const SAMPLE_RATE = 16000;

/**
 * Mic -> capture worklet -> VAD (elsewhere) -> WebSocket, one complete
 * speech segment at a time (buffered client-side, sent as one blob at
 * speech-end — see sendSegment) -> server transcribes, replies via LLM, and
 * streams back synthesized speech sentence by sentence -> playback worklet
 * -> speakers. The assistant can be interrupted mid-reply — see
 * interruptPlayback below.
 *
 * Three interchangeable STT backends (local/groq/webspeech — see
 * backend/stt/factory.py). The server announces which one is active, and
 * every Piper voice it has loaded, right after connecting
 * ({"type": "ready", sttProvider, voices, defaultVoiceId}), passed through
 * onMessage like everything else; App.jsx uses sttProvider to decide
 * whether to run Web Speech client-side and call sendTextSegment instead of
 * sendSegment, and voices/defaultVoiceId to populate a voice picker whose
 * choice gets passed into sendSegment/sendTextSegment per turn.
 *
 * `onLevel(rms)` ~25 times/sec, for the input meter.
 * `onPlaybackLevel(rms)` ~25 times/sec, computed from what's actually being
 *   sent to the speakers (see playback-processor.js) — real playback
 *   amplitude, for animating the assistant-speaking state with the actual
 *   waveform rather than a fake loop.
 * `onVadFrame(float32Frame)` once per 512-sample (32ms) chunk, for the VAD engine.
 * `isAssistantSpeakingRef` is a ref THIS HOOK WRITES INTO (created by the
 *   caller, also read by useVad for echo suppression — see App.jsx for why
 *   it has to be created outside both hooks to avoid a circular dependency).
 * `onMessage(message)` once per server JSON message:
 *   { type: 'ready', sttProvider, voices: [{ id, name, sampleRate }], defaultVoiceId }
 *   { type: 'transcript', turnId, text, sttMs, segmentMs, provider }
 *   { type: 'transcript-error', turnId, provider, error }
 *   { type: 'tts-chunk', turnId, sentenceIndex, text, receivedAt, llmMs?, ttsMs? }
 *     — audio for this chunk has already been queued for playback by the
 *     time this fires; llmMs/ttsMs are only present on sentenceIndex 0.
 *     Never fires for a turnId that isn't the current one — see sendSegment.
 *   { type: 'tts-done', turnId }
 *   { type: 'llm-error', turnId, provider, error }
 * The server never silently falls back to a different provider on failure,
 * so the error cases are real outcomes the caller needs to render.
 */
export function useAudioSession(
  wsUrl,
  onLevel,
  onPlaybackLevel,
  onVadFrame,
  onMessage,
  isAssistantSpeakingRef,
) {
  const [status, setStatus] = useState('idle'); // idle | connecting | connected | error
  const [assistantSpeaking, setAssistantSpeaking] = useState(false);

  const audioCtxRef = useRef(null);
  const streamRef = useRef(null);
  const socketRef = useRef(null);
  const playbackNodeRef = useRef(null);

  // currentTurnIdRef is the turn id the client currently accepts audio for —
  // set the instant a segment is SENT (sendSegment), not when audio for it
  // starts arriving. Anything with a different turnId, including a header
  // that arrives after we've already moved on, is stale and gets dropped.
  // This — not anything the server promises — is what actually keeps a
  // barged-in turn's late audio from playing over the new one.
  const currentTurnIdRef = useRef(null);
  const turnAudioStartedAtRef = useRef(null); // Date.now() when the current turn's first audio was queued
  const ttsDoneSeenRef = useRef(false); // server said no more sentences coming for this turn
  const queueDrainedRef = useRef(true); // playback worklet's queue has actually caught up to empty

  const setAssistantSpeakingBoth = useCallback(
    (value) => {
      if (isAssistantSpeakingRef) isAssistantSpeakingRef.current = value;
      setAssistantSpeaking(value);
    },
    [isAssistantSpeakingRef],
  );

  // "Done speaking" needs BOTH signals, not either alone: tts-done just
  // means the server won't send more sentences, but the last one(s) may
  // still be draining out of the speakers. A momentarily-empty queue
  // between two sentences of the SAME turn isn't "done" either — sentences
  // arrive with real gaps between them while the next one is still being
  // synthesized. Only their conjunction means "the assistant has actually
  // stopped talking."
  const maybeFinishAssistantSpeaking = useCallback(() => {
    if (ttsDoneSeenRef.current && queueDrainedRef.current) {
      setAssistantSpeakingBoth(false);
    }
  }, [setAssistantSpeakingBoth]);

  const disconnect = useCallback(() => {
    socketRef.current?.close();
    socketRef.current = null;

    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;

    audioCtxRef.current?.close();
    audioCtxRef.current = null;
    playbackNodeRef.current = null;

    currentTurnIdRef.current = null;
    turnAudioStartedAtRef.current = null;
    ttsDoneSeenRef.current = false;
    queueDrainedRef.current = true;

    onLevel?.(0);
    setAssistantSpeakingBoth(false);
    setStatus('idle');
  }, [onLevel, setAssistantSpeakingBoth]);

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
      playbackNodeRef.current = playbackNode;

      playbackNode.port.onmessage = (event) => {
        if (event.data.type === 'drained') {
          queueDrainedRef.current = true;
          maybeFinishAssistantSpeaking();
        } else if (event.data.type === 'level') {
          onPlaybackLevel?.(event.data.value);
        }
      };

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
            if (message.turnId !== currentTurnIdRef.current) {
              // Stale: audio from a turn we've since moved on from
              // (barge-in). Drop the header so its binary payload, when it
              // arrives, has nothing to pair with either.
              pendingChunkHeader = null;
              return;
            }
            pendingChunkHeader = message;
            if (message.sentenceIndex === 0) {
              turnAudioStartedAtRef.current = Date.now();
              ttsDoneSeenRef.current = false;
              queueDrainedRef.current = false;
              setAssistantSpeakingBoth(true);
            }
            return;
          }

          if (message.type === 'tts-done') {
            if (message.turnId === currentTurnIdRef.current) {
              ttsDoneSeenRef.current = true;
              maybeFinishAssistantSpeaking();
            }
            onMessage?.(message);
            return;
          }

          onMessage?.(message);
          return;
        }

        // Binary: audio for the most recently received tts-chunk header —
        // but only if that header actually matched the current turn (see
        // above). If it didn't, pendingChunkHeader is already null and this
        // chunk is discarded outright rather than played.
        if (!pendingChunkHeader) return;
        // Transfer ownership into the worklet thread instead of copying.
        playbackNode.port.postMessage(event.data, [event.data]);
        onMessage?.({ ...pendingChunkHeader, receivedAt: Date.now() });
        pendingChunkHeader = null;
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
  }, [
    wsUrl,
    onLevel,
    onPlaybackLevel,
    onVadFrame,
    onMessage,
    disconnect,
    maybeFinishAssistantSpeaking,
    setAssistantSpeakingBoth,
  ]);

  // Sends one complete VAD segment: a JSON header naming its boundaries
  // (plus the chosen TTS voice for whatever reply comes back — picked per
  // turn, not per connection, see App.jsx), immediately followed by the raw
  // PCM16 bytes. WebSocket delivery is ordered, so the server can just read
  // them as a pair. Also this is the moment "the current turn" changes
  // client-side — before any reply audio for it exists — so anything still
  // arriving for the OLD turn is immediately recognizable as stale.
  const sendSegment = useCallback((turnId, segment, voiceId) => {
    currentTurnIdRef.current = turnId;

    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN) return;

    socket.send(
      JSON.stringify({
        type: 'segment',
        turnId,
        startedAt: segment.startedAt,
        endedAt: segment.endedAt,
        durationMs: segment.durationMs,
        voice: voiceId,
      }),
    );
    socket.send(segment.pcm16.buffer);
  }, []);

  // Web Speech provider only: sends recognized TEXT instead of audio — no
  // binary follows. Same currentTurnIdRef timing/reasoning as sendSegment
  // above (this is its equivalent for that provider, not an addition to it).
  const sendTextSegment = useCallback((turnId, text, segment, voiceId) => {
    currentTurnIdRef.current = turnId;

    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN) return;

    const payload = {
      type: 'text-segment',
      turnId,
      startedAt: segment.startedAt,
      endedAt: segment.endedAt,
      durationMs: segment.durationMs,
      text,
      voice: voiceId,
    };
    socket.send(JSON.stringify(payload));
  }, []);

  // Barge-in. Order matters and is enforced here, not left to the caller:
  // stop audio FIRST (client-side, no network round trip — the user hears
  // silence instantly), THEN tell the server. Returns what happened so the
  // caller can log it, since useAudioSession doesn't own the event log.
  const interruptPlayback = useCallback(() => {
    playbackNodeRef.current?.port.postMessage({ type: 'stop' });

    const interruptedTurnId = currentTurnIdRef.current;
    const elapsedMs = turnAudioStartedAtRef.current
      ? Date.now() - turnAudioStartedAtRef.current
      : null;

    setAssistantSpeakingBoth(false);
    ttsDoneSeenRef.current = false;
    queueDrainedRef.current = true;

    const socket = socketRef.current;
    if (socket && socket.readyState === WebSocket.OPEN && interruptedTurnId) {
      socket.send(JSON.stringify({ type: 'cancel', turnId: interruptedTurnId }));
    }

    return { turnId: interruptedTurnId, elapsedMs };
  }, [setAssistantSpeakingBoth]);

  return {
    status,
    connect,
    disconnect,
    sendSegment,
    sendTextSegment,
    assistantSpeaking,
    interruptPlayback,
  };
}
