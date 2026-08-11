// Runs on the audio rendering thread, not the main thread.
//
// The AudioContext that owns this node is created with { sampleRate: 16000 },
// so the browser has already resampled the mic signal to 16 kHz mono before
// it reaches process(). All this processor does is:
//   1. buffer 128-sample render quanta into 512-sample (32ms) chunks
//   2. post each chunk to the main thread as raw Float32, for the VAD engine
//   3. post a coarse RMS level roughly 25 times/sec, for the input meter
//
// CHUNK_SIZE is not an arbitrary buffering choice: 512 samples (32ms) is
// also the exact frame size Silero VAD requires at 16kHz — see
// src/vad/silero.js, which hardcodes the same 512. Don't change this
// without checking there too.
//
// As of phase 3, audio is only sent to the server when useVad.js decides a
// VAD segment is complete (see its Float32->PCM16 conversion there) — this
// worklet no longer streams PCM16 continuously, since phase 1's loopback
// (the only thing that consumed a continuous stream) is gone.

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
    // this._buffer is reused every chunk, so a transferable message needs
    // its own independent backing buffer.
    const frame = this._buffer.slice();
    this.port.postMessage({ type: 'vad-frame', samples: frame.buffer }, [frame.buffer]);
    this._writeIndex = 0;
  }
}

registerProcessor('capture-processor', CaptureProcessor);
