import { readFileSync } from 'node:fs';
import { expect, test } from 'vitest';
import { joinLines, Tokenizer } from '../src/tokenizer';
import golden from './tokenizer_golden.json';

const read = (name: string) => readFileSync(new URL(`../public/tokenizer/${name}`, import.meta.url), 'utf8');
const tokenizer = new Tokenizer(JSON.parse(read('vocab.json')), read('merges.txt'));

test('matches the reference tokenizer on every recorded text', () => {
  const wrong = (golden as [string, number[]][]).filter(
    ([text, ids]) => JSON.stringify(tokenizer.encode(text)) !== JSON.stringify(ids),
  );
  expect(golden.length).toBeGreaterThan(400);
  expect(wrong.map(([text]) => text)).toEqual([]);
});

test('treats a typed control token as ordinary text', () => {
  expect(tokenizer.encode('<|endoftext|>')).not.toContain(50256);
});

test('joins lines but leaves other spacing alone', () => {
  expect(joinLines(' hi\r\n\n  my card  is lost \n thanks\n')).toBe('hi my card  is lost thanks');
});
