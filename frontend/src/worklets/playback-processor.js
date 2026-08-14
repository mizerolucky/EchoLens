// Runs on the audio rendering thread, not the main thread.
//
// Receives PCM16 chunks (ArrayBuffers, same 16kHz mono format sent to the
// server) over the message port, converts each to Float32, and queues them.
// process() drains the queue 128 samples at a time on every render quantum.
// If the queue runs dry, it outputs silence instead of underrunning.
//
// Barge-in support is two things:
//   - a { type: 'stop' } message that clears the queue immediately. This is
//     the client's half of "stop playback before any network message" — it
//     never touches the WebSocket, so there's no round trip between the
//     user starting to talk and the assistant going silent.
//   - a { type: 'drained' } message posted back to the main thread exactly
//     once whenever the queue transitions from non-empty to empty, so the
//     main thread can tell "finished this sentence, more on the way" apart
//     from "actually done talking" (see useAudioSession.js).
//
// It also posts a coarse RMS level of what's actually being OUTPUT, same
// throttling as capture-processor.js's input level (every 4th render
// quantum, ~32ms) — this drives the assistant-speaking animation in the UI
// with the real playback waveform, not a fake loop. Silence (including
// underrun) naturally reports 0, which is what makes the animation settle
// back to calm the instant the queue actually empties.

class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._queue = []; // array of Float32Array chunks waiting to play
    this._readOffset = 0; // read position into queue[0]
    this._levelCounter = 0;
    this.port.onmessage = (event) => {
      if (event.data.type === 'stop') {
        this._queue = [];
        this._readOffset = 0;
        return;
      }

      const int16 = new Int16Array(event.data);
      const float32 = new Float32Array(int16.length);
      for (let i = 0; i < int16.length; i++) {
        float32[i] = int16[i] / (int16[i] < 0 ? 32768 : 32767);
      }
      this._queue.push(float32);
    };
  }

  process(_inputs, outputs) {
    const output = outputs[0][0];
    const hadAudio = this._queue.length > 0;

    for (let i = 0; i < output.length; i++) {
      if (this._queue.length === 0) {
        output[i] = 0; // underrun (or stopped): play silence rather than stall
        continue;
      }
      const current = this._queue[0];
      output[i] = current[this._readOffset++];
      if (this._readOffset >= current.length) {
        this._queue.shift();
        this._readOffset = 0;
      }
    }

    if (hadAudio && this._queue.length === 0) {
      this.port.postMessage({ type: 'drained' });
    }

    this._levelCounter++;
    if (this._levelCounter >= 4) {
      this._levelCounter = 0;
      let sumSquares = 0;
      for (let i = 0; i < output.length; i++) {
        sumSquares += output[i] * output[i];
      }
      const rms = Math.sqrt(sumSquares / output.length);
      this.port.postMessage({ type: 'level', value: rms });
    }

    return true; // keep the processor alive
  }
}

registerProcessor('playback-processor', PlaybackProcessor);
