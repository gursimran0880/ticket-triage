import { afterEach, expect, test, vi } from 'vitest';
import { download } from '../src/runtime';

const body = (...chunks: number[][]) =>
  new ReadableStream<Uint8Array>({
    start(c) {
      for (const chunk of chunks) c.enqueue(Uint8Array.from(chunk));
      c.close();
    },
  });
const serve = (stream: ReadableStream | null, init: ResponseInit = {}) =>
  vi.stubGlobal('fetch', async () => new Response(stream, init));
afterEach(() => vi.unstubAllGlobals());

test('joins the pieces and ends on the real total', async () => {
  serve(body([1, 2], [3], [4, 5]), { headers: { 'content-length': '5' } });
  const progress = vi.fn();
  expect([...(await download('/m', progress))]).toEqual([1, 2, 3, 4, 5]);
  expect(progress).toHaveBeenLastCalledWith(5, 5);
});

test('works when the server does not announce a size', async () => {
  serve(body([1, 2], [3], [4, 5]));
  expect([...(await download('/m', () => {}))]).toEqual([1, 2, 3, 4, 5]);
});

test('a short or refused download is an error, never a model', async () => {
  serve(body([1, 2]), { headers: { 'content-length': '5' } });
  await expect(download('/m', () => {})).rejects.toThrow('cut short');
  serve(null, { status: 404 });
  await expect(download('/m', () => {})).rejects.toThrow('404');
});
