import type { InferenceSession } from 'onnxruntime-web';
import model from './model.json';
import type { FromWorker, ToWorker } from './protocol';
import { classify, createSession, download, threadCount } from './runtime';
import { joinLines, Tokenizer } from './tokenizer';

const MODEL_URL: string = import.meta.env.VITE_MODEL_URL || model.url;
const CACHE = 'ticket-triage-models';
// The checksum is part of the key, so a new model version is never confused with an old one.
const CACHE_KEY = `/cached-model/${model.sha256}`;

const send = (message: FromWorker) => self.postMessage(message);
const explain = (error: unknown) => (error instanceof Error ? error.message : String(error));

class LoadError extends Error {
  constructor(readonly reason: 'download' | 'damaged' | 'start', cause: unknown) {
    super(explain(cause));
  }
}

async function sha256(data: Uint8Array): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', data as Uint8Array<ArrayBuffer>);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

/** Private windows and full disks can refuse storage. The site still works, it just downloads again. */
async function openCache(): Promise<Cache | undefined> {
  try {
    return await caches.open(CACHE);
  } catch {
    return undefined;
  }
}

async function getModel(): Promise<Uint8Array> {
  const cache = await openCache();
  const saved = await cache?.match(CACHE_KEY);
  if (saved) {
    const data = new Uint8Array(await saved.arrayBuffer());
    if ((await sha256(data)) === model.sha256) return data;
    await cache?.delete(CACHE_KEY);
  }
  let data: Uint8Array;
  try {
    // The known size keeps progress honest even if the server does not announce one.
    data = await download(MODEL_URL, (received) => send({ type: 'progress', received, total: model.bytes }));
  } catch (error) {
    throw new LoadError('download', error);
  }
  if ((await sha256(data)) !== model.sha256) {
    throw new LoadError('damaged', 'The file does not match its published checksum');
  }
  try {
    for (const old of (await cache?.keys()) ?? []) await cache?.delete(old);
    await cache?.put(CACHE_KEY, new Response(data as Uint8Array<ArrayBuffer>));
  } catch {
    // Not enough storage: carry on without saving.
  }
  return data;
}

async function getTokenizer(): Promise<Tokenizer> {
  try {
    const [vocab, merges] = await Promise.all(
      ['vocab.json', 'merges.txt'].map(async (name) => {
        const response = await fetch(`${import.meta.env.BASE_URL}tokenizer/${name}`);
        if (!response.ok) throw new Error(`${name}: ${response.status}`);
        return response.text();
      }),
    );
    return new Tokenizer(JSON.parse(vocab), merges);
  } catch (error) {
    throw new LoadError('download', error);
  }
}

async function load(threads: number) {
  // Check before the download, not after it.
  if (typeof WebAssembly === 'undefined') throw new LoadError('start', 'WebAssembly is not available');
  const [tokenizer, data] = await Promise.all([getTokenizer(), getModel()]);
  send({ type: 'starting' });
  try {
    const session = await createSession(data, threads);
    await classify(session, [0]); // the first run is slow; get it over with before a real message
    return { tokenizer, session };
  } catch (error) {
    throw new LoadError('start', error);
  }
}

let loading: Promise<{ tokenizer: Tokenizer; session: InferenceSession }> | undefined;
let queue = Promise.resolve();

self.onmessage = ({ data }: MessageEvent<ToWorker>) => {
  if (data.type === 'load') {
    if (loading) return;
    const threads = data.singleThread ? 1 : threadCount();
    loading = load(threads);
    loading.then(
      () => send({ type: 'ready', threads }),
      (error) => {
        loading = undefined; // allow another try
        const reason = error instanceof LoadError ? error.reason : 'start';
        send({ type: 'failed', reason, detail: explain(error) });
      },
    );
    return;
  }
  // One message at a time: a session cannot run two at once.
  queue = queue.then(async () => {
    try {
      if (!loading) throw new Error('The model is not loaded');
      const { tokenizer, session } = await loading;
      const began = performance.now();
      const ids = tokenizer.encode(joinLines(data.text));
      if (!ids.length) throw new Error('The message is empty');
      const scores = await classify(session, ids.slice(0, model.maxTokens));
      send({
        type: 'scores', id: data.id, scores, tokens: ids.length,
        truncated: ids.length > model.maxTokens, ms: performance.now() - began,
      });
    } catch (error) {
      send({ type: 'error', id: data.id, detail: explain(error) });
    }
  });
};
