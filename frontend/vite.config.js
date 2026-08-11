import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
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
