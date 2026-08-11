// Runs on the audio rendering thread, not the main thread.
//
// Receives PCM16 chunks (ArrayBuffers, same 16kHz mono format sent to the
// server) over the message port, converts each to Float32, and queues them.
// process() drains the queue 128 samples at a time on every render quantum.
// If the queue runs dry, it outputs silence instead of underrunning.

class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._queue = []; // array of Float32Array chunks waiting to play
    this._readOffset = 0; // read position into queue[0]
    this.port.onmessage = (event) => {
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

    for (let i = 0; i < output.length; i++) {
      if (this._queue.length === 0) {
        output[i] = 0; // underrun: play silence rather than stall
        continue;
      }
      const current = this._queue[0];
      output[i] = current[this._readOffset++];
      if (this._readOffset >= current.length) {
        this._queue.shift();
        this._readOffset = 0;
      }
    }

    return true; // keep the processor alive
  }
}

registerProcessor('playback-processor', PlaybackProcessor);
