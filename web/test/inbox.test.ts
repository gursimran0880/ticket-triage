// @vitest-environment happy-dom
import { readFileSync } from 'node:fs';
import { beforeEach, expect, test, vi } from 'vitest';
import model from '../src/model.json';
import type { FromWorker, ToWorker } from '../src/protocol';

// The real page and main.ts, with a stand-in worker whose answers each test chooses.
const html = readFileSync('index.html', 'utf8').match(/<body>([\s\S]*)<script/)![1];
let posted: ToWorker[];
let stopped: number;
let started: number;
let worker: { onmessage: (e: { data: FromWorker }) => void; onerror: (e: { message: string }) => void };

const $ = <T extends HTMLElement>(selector: string) => document.querySelector<T>(selector)!;
const tickets = () => [...document.querySelectorAll<HTMLElement>('.ticket')];
const button = (text: string) => [...document.querySelectorAll('button')].find((b) => b.textContent!.startsWith(text))!;
const reply = (data: FromWorker) => worker.onmessage({ data });
const count = (type: ToWorker['type']) => posted.filter((m) => m.type === type).length;
const answer = (id: number, label: string, score: number) =>
  reply({
    type: 'scores', id, tokens: 5, truncated: false, ms: 80,
    scores: Float32Array.from(model.labels, (l) => (l === label ? score : 0)),
  });
const send = (text: string) => {
  $<HTMLTextAreaElement>('#message').value = text;
  $('#compose').dispatchEvent(new Event('submit', { cancelable: true }));
};
const SURE = 20;
const UNSURE = 1;

beforeEach(async () => {
  vi.resetModules();
  posted = [];
  stopped = 0;
  started = 0;
  document.body.innerHTML = html;
  location.hash = '';
  vi.stubGlobal('scrollTo', () => {});
  vi.stubGlobal('Worker', class {
    onmessage = () => {};
    onerror = () => {};
    constructor() { worker = this; started++; }
    postMessage(message: ToWorker) { posted.push(message); }
    terminate() { stopped++; }
  });
  await import('../src/main');
});

const openTicket = (id: number) => $(`[data-ticket="${id}"]`).click();

test('asks before a large download, and downloads once', () => {
  expect(count('load')).toBe(0);
  expect($('#model').textContent).toContain('94 MB');
  button('Download model').click();
  send('Where is my card?');
  expect(count('load')).toBe(1);
  reply({ type: 'progress', received: 47e6, total: model.bytes });
  expect($('#model').textContent).toContain('47 of 94 MB');
});

test('a message typed before the model is ready is routed once it is', () => {
  send('My card was swallowed');
  expect(tickets()[0].textContent).toContain('Waiting for model');
  reply({ type: 'ready', threads: 4 });
  expect(count('classify')).toBe(tickets().length);
  answer(13, 'card_swallowed', SURE);
  expect(tickets()[0].textContent).toContain('Card swallowed');
  expect($('#announcer').textContent).toBe('Routed to Card swallowed, over 99% confident.');
});

test('an unsure message waits for a human, who can choose and undo', () => {
  reply({ type: 'ready', threads: 4 });
  answer(1, 'card_arrival', UNSURE);
  $('[data-filter=human]').click();
  expect(tickets()).toHaveLength(1);
  openTicket(1);
  expect($('#detail .decision').textContent).toBe('Needs a human');
  $('.guesses button').click();
  expect($('#detail .decision').textContent).toBe('Card arrival');
  expect($('[data-filter=human]').textContent).toBe('Needs a human 0');
  expect(tickets()).toHaveLength(1); // still open, so the choice can be undone
  button('Undo my choice').click();
  expect($('[data-filter=human]').textContent).toBe('Needs a human 1');
  $('.guesses button').click();
  openTicket(1);
  expect(tickets()).toHaveLength(0);
});

test('the category menu moves a ticket only when its button is pressed', () => {
  reply({ type: 'ready', threads: 4 });
  answer(1, 'card_arrival', UNSURE);
  openTicket(1);
  const menu = $<HTMLSelectElement>('#other');
  expect(button('Move ticket').hasAttribute('disabled')).toBe(true);
  menu.value = 'age_limit';
  menu.dispatchEvent(new Event('change'));
  answer(2, 'lost_or_stolen_card', SURE); // another ticket finishing must not reset the menu
  expect($('#other')).toBe(menu);
  expect(menu.value).toBe('age_limit');
  expect($('#detail .decision').textContent).toBe('Needs a human');
  button('Move ticket').click();
  expect($('#detail .decision').textContent).toBe('Age limit');
});

test('typed HTML is shown as text and an empty message is ignored', () => {
  const before = tickets().length;
  send('   \n ');
  expect(tickets()).toHaveLength(before);
  send('<img src=x onerror=alert(1)>');
  expect(document.querySelector('main img')).toBeNull();
  expect($('.ticket[aria-expanded=true] .text').textContent).toBe('<img src=x onerror=alert(1)>');
});

test('a failed download keeps the message and can be tried again', () => {
  vi.spyOn(console, 'error').mockImplementation(() => {});
  send('Where is my card?');
  reply({ type: 'failed', reason: 'download', detail: '' });
  expect($('#model [role=alert]').textContent).toContain('didn’t finish downloading');
  expect(tickets()[0].textContent).toContain('Where is my card?');
  button('Try again').click();
  expect(count('load')).toBe(2);
});

test('after the model’s script fails to arrive, trying again uses a fresh worker', () => {
  vi.spyOn(console, 'error').mockImplementation(() => {});
  button('Download model').click();
  worker.onerror({ message: '' });
  expect($('#model [role=alert]').textContent).toContain('didn’t finish downloading');
  button('Try again').click();
  expect([started, stopped, count('load')]).toEqual([2, 1, 2]);
  reply({ type: 'ready', threads: 4 });
  expect($('#model').textContent).toContain('Model running');
});

test('a script that fails before anyone asks for the model shows no error', () => {
  vi.spyOn(console, 'error').mockImplementation(() => {});
  worker.onerror({ message: '' });
  expect($('#model').textContent).toContain('Download model');
  button('Download model').click();
  expect([started, count('load')]).toEqual([2, 1]);
});

test('a model that never finishes starting is restarted once, with one thread', () => {
  vi.useFakeTimers();
  vi.spyOn(console, 'warn').mockImplementation(() => {});
  try {
    button('Download model').click();
    reply({ type: 'starting' });
    vi.advanceTimersByTime(19_000);
    expect(stopped).toBe(0);
    vi.advanceTimersByTime(2_000);
    expect([stopped, posted.at(-1)]).toEqual([1, { type: 'load', singleThread: true }]);
    reply({ type: 'starting' });
    vi.advanceTimersByTime(60_000);
    expect(stopped).toBe(1); // one thread may be slow, so it gets all the time it needs
    reply({ type: 'ready', threads: 1 });
    expect($('#model').textContent).toContain('Model running');
  } finally {
    vi.useRealTimers();
  }
});

test('a normal start is never restarted', () => {
  vi.useFakeTimers();
  try {
    button('Download model').click();
    reply({ type: 'starting' });
    reply({ type: 'ready', threads: 4 });
    vi.advanceTimersByTime(60_000);
    expect(stopped).toBe(0);
  } finally {
    vi.useRealTimers();
  }
});

test('one ticket is open at a time, and its category lights up in the band', () => {
  reply({ type: 'ready', threads: 4 });
  answer(4, 'card_swallowed', SURE);
  answer(7, 'change_pin', SURE);
  const lit = () => [...document.querySelectorAll('#inbox .handwriting:not(.few) .lit')].map((name) => name.textContent);
  openTicket(4);
  expect(lit()).toEqual(['Card swallowed']);
  openTicket(7);
  expect(lit()).toEqual(['Change PIN']);
  expect(document.querySelectorAll('.answer')).toHaveLength(1);
  openTicket(7);
  expect(document.querySelectorAll('.answer, .lit')).toHaveLength(0);
});

test('every handwritten name is one of the model’s categories', async () => {
  const { written } = await import('../src/band');
  expect(written.filter((label) => !model.labels.includes(label))).toEqual([]);
});

test('the results page shows the final test, not the tuning numbers', () => {
  const final = JSON.parse(readFileSync('../results/final_test.json', 'utf8'));
  const row = [...document.querySelectorAll('#results tbody tr')][0].textContent;
  const show = (value: number) => `${(value * 100).toFixed(1)}%`;
  expect(row).toBe(`Accuracy${show(final.baseline.accuracy)}${show(final.browser.accuracy)}`);
  expect($('#results').textContent).not.toMatch(/undefined|NaN|Not measured/);
});
