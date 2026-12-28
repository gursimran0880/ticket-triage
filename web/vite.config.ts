import { defineConfig } from 'vitest/config';

// These two headers unlock multi-threaded WebAssembly. public/_headers repeats them in production.
const headers = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  // Load ONNX Runtime's own files by URL, so its helper threads can find them after bundling.
  resolve: { conditions: ['onnxruntime-web-use-extern-wasm', 'module', 'browser', 'development|production'] },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  worker: { format: 'es' },
  build: { target: 'es2022', assetsInlineLimit: 0 },
  // The results page reads ../results, so the numbers shown are the numbers measured.
  server: { port: 3001, strictPort: true, headers, fs: { allow: ['..'] } },
  preview: { port: 3001, strictPort: true, headers },
  test: { environment: 'node' },
});
