import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  optimizeDeps: {
    // onnxruntime-web's wasm backend loads ort-wasm-simd-threaded.mjs itself,
    // at runtime, via a dynamic import() built from ort.env.wasm.wasmPaths.
    // If esbuild pre-bundles onnxruntime-web, it rewrites that dynamic
    // import in a way that makes Vite's dev server treat the /public/ort/
    // .mjs file as source being imported from application code, which it
    // then refuses to serve. Excluding the package from pre-bundling leaves
    // that dynamic import alone so it hits /public/ort as a plain runtime
    // fetch instead.
    exclude: ['onnxruntime-web'],
  },
  build: {
    assetsInlineLimit: (filePath) => {
      // AudioWorklet processors are loaded via `new URL(..., import.meta.url)`
      // and must exist as real files at runtime — inlining them as base64
      // data: URLs would still technically work, but defeats the point of
      // giving each worklet its own file. Force them to stay separate;
      // let every other asset use Vite's default inlining heuristic.
      if (filePath.includes('/worklets/')) return false
    },
  },
})
