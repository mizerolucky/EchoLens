// Runs on the audio rendering thread, not the main thread.
//
// The AudioContext that owns this node is created with { sampleRate: 16000 },
// so the browser has already resampled the mic signal to 16 kHz mono before
// it reaches process(). All this processor does is:
//   1. buffer 128-sample render quanta into 512-sample (32ms) chunks
//   2. convert Float32 samples (range -1..1) to PCM16 (Int16, range -32768..32767)
//   3. post the PCM16 chunk to the main thread as a transferable ArrayBuffer
//   4. post the same 512 samples again as raw Float32, for the VAD engine
//
// CHUNK_SIZE is not an arbitrary buffering choice: 512 samples (32ms) is
// also the exact frame size Silero VAD requires at 16kHz. Both consumers
// (the WebSocket send and the VAD engine, wired up on the main thread) piggy
// back on the same 32ms boundary. Don't change this without checking
// src/vad/silero.js — it hardcodes the same 512.
//
// It also posts a coarse RMS level roughly 25 times/sec so the UI can drive
// an input meter without re-running math on the main thread.

const CHUNK_SIZE = 512; // samples = 32ms at 16kHz = Silero VAD's required frame size

class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buffer = new Float32Array(CHUNK_SIZE);
    this._writeIndex = 0;
    this._levelCounter = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channel = input[0]; // mono: only read channel 0

    for (let i = 0; i < channel.length; i++) {
      this._buffer[this._writeIndex++] = channel[i];
      if (this._writeIndex === CHUNK_SIZE) {
        this._flush();
      }
    }

    // Cheap level meter, throttled to every 4th render quantum (~8ms * 4 = 32ms).
    this._levelCounter++;
    if (this._levelCounter >= 4) {
      this._levelCounter = 0;
      let sumSquares = 0;
      for (let i = 0; i < channel.length; i++) {
        sumSquares += channel[i] * channel[i];
      }
      const rms = Math.sqrt(sumSquares / channel.length);
      this.port.postMessage({ type: 'level', value: rms });
    }

    return true; // keep the processor alive
  }

  _flush() {
    const pcm16 = new Int16Array(CHUNK_SIZE);
    for (let i = 0; i < CHUNK_SIZE; i++) {
      // Clamp to -1..1 then scale to the full Int16 range.
      const sample = Math.max(-1, Math.min(1, this._buffer[i]));
      pcm16[i] = sample < 0 ? sample * 32768 : sample * 32767;
    }
    this.port.postMessage({ type: 'chunk', buffer: pcm16.buffer }, [pcm16.buffer]);

    // Separate copy for VAD: this._buffer is reused every chunk, so a
    // transferable message needs its own independent backing buffer.
    const vadFrame = this._buffer.slice();
    this.port.postMessage({ type: 'vad-frame', samples: vadFrame.buffer }, [vadFrame.buffer]);

    this._writeIndex = 0;
  }
}

registerProcessor('capture-processor', CaptureProcessor);
