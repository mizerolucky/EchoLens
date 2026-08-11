// Wraps the Silero VAD v5 ONNX session. Confirmed against the actual model
// file (frontend/public/models/silero_vad.onnx) with onnxruntime, not
// guessed from docs — see the three inputs below.
import * as ort from 'onnxruntime-web/wasm';

// Vite structurally refuses to resolve an ESM import that points into
// public/ — a file there can only be reached via a plain URL string, never
// an import specifier. So instead of copying ORT's runtime files into
// public/, import them straight out of node_modules with the `?url` suffix,
// which makes Vite emit each as a real, fingerprinted asset and hand back
// its URL as a string. onnxruntime-web exposes these two files as its own
// subpath exports (confirmed in its package.json — not a `dist/...` path).
import ortWasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import ortMjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';

const MODEL_URL = '/models/silero_vad.onnx';
const SAMPLE_RATE = 16000;
export const FRAME_SAMPLES = 512; // the only frame size Silero v5 is valid for at 16kHz
const CONTEXT_SAMPLES = 64; // tail of the previous frame, concatenated in front of the next
const STATE_SHAPE = [2, 1, 128]; // [layers, batch, hidden] recurrent state

// The shipped WASM binary supports multithreading, but that requires
// SharedArrayBuffer, which requires COOP/COEP response headers Vite's dev
// server doesn't set. Force single-threaded — Silero is small enough that
// it stays well under the 32ms-per-frame budget even so.
ort.env.wasm.numThreads = 1;
// Object form (confirmed in onnxruntime-common's env.d.ts for this exact
// installed version): override the .wasm and .mjs paths independently
// instead of a shared prefix, pointing straight at the Vite-resolved URLs.
ort.env.wasm.wasmPaths = { wasm: ortWasmUrl, mjs: ortMjsUrl };

let sessionPromise = null;

function getSession() {
  if (!sessionPromise) {
    sessionPromise = ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ['wasm'],
    });
  }
  return sessionPromise;
}

/**
 * Creates a Silero VAD engine instance. Frames MUST be fed to processFrame()
 * one at a time, in order — the recurrent state and the 64-sample context
 * window are only valid as a continuous sequence.
 */
export async function createSileroVad() {
  const session = await getSession();
  let state = new Float32Array(2 * 1 * 128);
  let context = new Float32Array(CONTEXT_SAMPLES);

  function reset() {
    state = new Float32Array(2 * 1 * 128);
    context = new Float32Array(CONTEXT_SAMPLES);
  }

  async function processFrame(frame) {
    if (frame.length !== FRAME_SAMPLES) {
      throw new Error(`Silero VAD expects ${FRAME_SAMPLES}-sample frames, got ${frame.length}`);
    }

    const input = new Float32Array(CONTEXT_SAMPLES + FRAME_SAMPLES);
    input.set(context, 0);
    input.set(frame, CONTEXT_SAMPLES);

    const feeds = {
      input: new ort.Tensor('float32', input, [1, input.length]),
      state: new ort.Tensor('float32', state, STATE_SHAPE),
      sr: new ort.Tensor('int64', BigInt64Array.from([BigInt(SAMPLE_RATE)]), []),
    };

    const results = await session.run(feeds);

    state = results.stateN.data; // carry recurrent state into the next call
    context = frame.slice(-CONTEXT_SAMPLES); // tail of this frame becomes next call's context

    return results.output.data[0]; // speech probability, 0..1
  }

  return { processFrame, reset };
}
