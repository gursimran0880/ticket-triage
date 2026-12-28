import { classify, createSession, download } from './runtime';

/** Softmax ignores a shift shared by every score, so remove it before comparing. */
function centre(scores: Float32Array): Float32Array {
  const mean = scores.reduce((sum, v) => sum + v, 0) / scores.length;
  return scores.map((v) => v - mean);
}

self.onmessage = async ({ data }: MessageEvent<{ variant: string; threads: number }>) => {
  try {
    const golden = await (await fetch('/model/spike.json')).json();
    let start = performance.now();
    const model = await download(`/model/spike-${data.variant}.onnx`, () => {});
    const downloadMs = performance.now() - start;
    start = performance.now();
    const session = await createSession(model, data.threads);
    const startMs = performance.now() - start;

    const picks: string[] = [];
    let largestGap = 0;
    for (const [i, ids] of golden.ids.entries()) {
      const scores = await classify(session, ids);
      picks.push(golden.words[scores.indexOf(Math.max(...scores))]);
      const want = Float32Array.from(golden.logits[data.variant][i]);
      const [a, b] = [centre(scores), centre(want)];
      a.forEach((v, k) => (largestGap = Math.max(largestGap, Math.abs(v - b[k]))));
    }
    const speed: Record<number, number> = {};
    for (const length of [12, 40, 128]) {
      const ids = Array.from({ length }, (_, i) => 1000 + i * 37);
      const times: number[] = [];
      for (let run = 0; run < 7; run++) {
        start = performance.now();
        await classify(session, ids);
        times.push(performance.now() - start);
      }
      speed[length] = Math.round(times.sort((a, b) => a - b)[3]);
    }
    const memory = await (performance as unknown as { measureUserAgentSpecificMemory?: () => Promise<{ bytes: number }> }).measureUserAgentSpecificMemory?.().catch(() => undefined);
    self.postMessage({ ...data, memoryMB: memory && Math.round(memory.bytes / 1e6), isolated: self.crossOriginIsolated, megabytes: Math.round(model.length / 1e6), downloadMs: Math.round(downloadMs), startMs: Math.round(startMs), picks, largestGap, medianMsByTokens: speed });
  } catch (error) {
    self.postMessage({ ...data, error: String(error) });
  }
};
