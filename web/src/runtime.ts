import * as ort from 'onnxruntime-web/wasm';
import mjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';

/** Half the logical processors, at most 4: more threads gain little and make the device sluggish. */
export function threadCount(): number {
  if (!self.crossOriginIsolated) return 1;
  return Math.max(1, Math.min(4, Math.floor((navigator.hardwareConcurrency || 2) / 2)));
}

export async function createSession(model: Uint8Array, threads = threadCount()) {
  ort.env.wasm.wasmPaths = { mjs: mjsUrl, wasm: wasmUrl };
  ort.env.wasm.numThreads = threads;
  return ort.InferenceSession.create(model, { executionProviders: ['wasm'] });
}

export async function classify(session: ort.InferenceSession, ids: number[]): Promise<Float32Array> {
  const { logits } = await session.run({
    ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]),
    last: new ort.Tensor('int64', BigInt64Array.of(BigInt(ids.length - 1)), [1]),
  });
  return logits.data as Float32Array;
}

/** Download with real progress, straight into one buffer so the model is never held twice. */
export async function download(
  url: string,
  onProgress: (received: number, total: number) => void,
): Promise<Uint8Array> {
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`Download failed (${response.status})`);
  const total = Number(response.headers.get('content-length')) || 0;
  let buffer = new Uint8Array(total);
  let received = 0;
  let reported = 0;
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (received + value.length > buffer.length) {
      const larger = new Uint8Array(Math.max(received + value.length, buffer.length * 2));
      larger.set(buffer.subarray(0, received));
      buffer = larger;
    }
    buffer.set(value, received);
    received += value.length;
    // Ten updates a second look smooth; one per network chunk would be thousands.
    if (performance.now() - reported > 100) {
      reported = performance.now();
      onProgress(received, total);
    }
  }
  onProgress(received, total);
  if (total && received < total) throw new Error('Download was cut short');
  return received === buffer.length ? buffer : buffer.slice(0, received);
}
