import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { afterEach, beforeEach, expect, test, vi } from 'vitest';
import type { FromWorker, ToWorker } from '../src/protocol';
import { Tokenizer } from '../src/tokenizer';

// The real worker with a five-byte "model": only the ONNX engine itself is replaced.
const MODEL = [1, 2, 3, 4, 5];
const sha256 = createHash('sha256').update(Uint8Array.from(MODEL)).digest('hex');
const file = (name: string) => readFileSync(new URL(`../public/tokenizer/${name}`, import.meta.url), 'utf8');
const tokenizer = new Tokenizer(JSON.parse(file('vocab.json')), file('merges.txt'));

let sent: FromWorker[];
let served: number[] | 'missing';
let downloads: number;
let running: number;
let read: number[][];
let saved: Map<string, Response>;

const post = (data: ToWorker) => (self as any).onmessage({ data });
const until = (type: FromWorker['type'], count = 1) =>
  vi.waitFor(() => {
    const found = sent.filter((m) => m.type === type);
    if (found.length < count) throw new Error(`no ${type} yet: ${JSON.stringify(sent)}`);
    return found.at(-1) as any;
  });

const storage = {
  open: async () => ({
    match: async (key: string) => saved.get(key)?.clone(),
    put: async (key: string, value: Response) => void saved.set(key, value),
    delete: async (key: string) => saved.delete(key),
    keys: async () => [...saved.keys()],
  }),
};

async function startWorker() {
  vi.resetModules();
  sent = [];
  vi.doMock('../src/model.json', () => ({
    default: { url: '/model.onnx', bytes: MODEL.length, sha256, maxTokens: 128, labels: ['a', 'b'] },
  }));
  vi.doMock('../src/runtime', async (original) => ({
    ...(await original<typeof import('../src/runtime')>()),
    createSession: async () => ({}),
    classify: async (_: unknown, ids: number[]) => {
      if (++running > 1) throw new Error('two messages at once');
      read.push(ids);
      await new Promise((r) => setTimeout(r, 2));
      running--;
      return Float32Array.of(1, 2);
    },
  }));
  await import('../src/model.worker');
}

beforeEach(async () => {
  served = MODEL;
  downloads = running = 0;
  read = [];
  saved = new Map();
  vi.stubGlobal('self', globalThis);
  vi.stubGlobal('postMessage', (m: FromWorker) => sent.push(m));
  vi.stubGlobal('caches', storage);
  vi.stubGlobal('fetch', async (url: string) => {
    if (url.includes('tokenizer/')) return new Response(file(url.split('/').at(-1)!));
    downloads++;
    return served === 'missing' ? new Response(null, { status: 404 }) : new Response(Uint8Array.from(served));
  });
  await startWorker();
});
afterEach(() => vi.unstubAllGlobals());

test('a second visit uses the saved model without downloading', async () => {
  post({ type: 'load' });
  await until('ready');
  expect(downloads).toBe(1);
  await startWorker();
  post({ type: 'load' });
  await until('ready');
  expect(downloads).toBe(1);
});

test('a saved copy that has gone bad is downloaded again', async () => {
  saved.set(`/cached-model/${sha256}`, new Response('rubbish'));
  post({ type: 'load' });
  await until('ready');
  expect(downloads).toBe(1);
});

test('a damaged download is refused, not saved, and can be tried again', async () => {
  served = [1, 2, 3, 4, 6];
  post({ type: 'load' });
  expect((await until('failed')).reason).toBe('damaged');
  expect(saved.size).toBe(0);
  served = 'missing';
  post({ type: 'load' });
  expect((await until('failed', 2)).reason).toBe('download');
  served = MODEL;
  post({ type: 'load' });
  await until('ready');
});

test('works where the browser blocks storage', async () => {
  vi.stubGlobal('caches', { open: async () => Promise.reject(new Error('denied')) });
  post({ type: 'load' });
  await until('ready');
});

test('a browser without WebAssembly is told before any download', async () => {
  vi.stubGlobal('WebAssembly', undefined);
  post({ type: 'load' });
  expect((await until('failed')).reason).toBe('start');
  expect(downloads).toBe(0);
});

test('reads messages one at a time, joins their lines and cuts long ones', async () => {
  post({ type: 'load' });
  await until('ready');
  read = [];
  post({ type: 'classify', id: 1, text: 'my card\nis lost' });
  post({ type: 'classify', id: 2, text: 'lost '.repeat(300) });
  await until('scores', 2);
  expect(sent.filter((m) => m.type === 'scores').map((m) => [m.id, m.truncated])).toEqual([[1, false], [2, true]]);
  expect(read[0]).toEqual(tokenizer.encode('my card is lost'));
  expect(read[1]).toHaveLength(128);
});
