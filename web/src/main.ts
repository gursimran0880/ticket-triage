import '@fontsource-variable/hanken-grotesk';
import './style.css';
import { h } from './dom';
import model from './model.json';
import type { FromWorker, ToWorker } from './protocol';
import { renderResults } from './results';
import { againstCutoff, categoryName, percent, route, type Routing } from './routing';
import { samples } from './samples';

interface Ticket {
  id: number;
  text: string;
  sample: boolean;
  routing?: Routing;
  truncated?: boolean;
  ms?: number;
  error?: string;
  assigned?: string; // category chosen by a person
}

type ModelState =
  | { step: 'idle' }
  | { step: 'loading'; received: number }
  | { step: 'starting' }
  | { step: 'ready' }
  | { step: 'failed'; reason: 'download' | 'damaged' | 'start' };

type Filter = 'all' | 'human' | 'routed';

const megabytes = (bytes: number) => Math.round(bytes / 1e6);
const size = `${megabytes(model.bytes)} MB`;
const LIMIT = 2000;
const categories = model.labels
  .map((label): [string, string] => [label, categoryName(label)])
  .sort((a, b) => a[1].localeCompare(b[1]));

let nextId = 1;
const tickets: Ticket[] = samples.map((text) => ({ id: nextId++, text, sample: true }));
let state: ModelState = { step: 'idle' };
let filter: Filter = 'all';
let selected: number | undefined = tickets[0].id;
let shownDetail = '';
let readingOnPhone = false; // on narrow screens the open ticket covers the list

const START_LIMIT = 20_000; // ms
let worker = startWorker();
let startTimer: ReturnType<typeof setTimeout> | undefined;
let oneThread = false;
const post = (message: ToWorker) => worker.postMessage(message);
const element = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const needsHuman = (t: Ticket) => t.routing?.queue === 'human' && !t.assigned;
const isRouted = (t: Ticket) => Boolean(t.assigned) || t.routing?.queue === 'auto';
const shows: Record<Filter, (t: Ticket) => boolean> = { all: () => true, human: needsHuman, routed: isRouted };

function loadModel() {
  if (state.step !== 'idle' && state.step !== 'failed') return;
  state = { step: 'loading', received: 0 };
  post({ type: 'load', singleThread: oneThread });
  renderModel();
  renderInbox();
}

function startWorker() {
  const next = new Worker(new URL('./model.worker.ts', import.meta.url), { type: 'module' });
  next.onmessage = receive;
  next.onerror = (event) => {
    console.error('Worker error:', event.message);
    clearTimeout(startTimer);
    state = { step: 'failed', reason: 'start' };
    renderModel();
    renderInbox();
  };
  return next;
}

/** Some browsers never finish starting the extra threads and report no error, so try again with one. */
function restartWithOneThread() {
  console.warn('The model did not start in time. Trying again with one thread.');
  worker.terminate();
  worker = startWorker();
  oneThread = true;
  post({ type: 'load', singleThread: true });
}

function receive({ data }: MessageEvent<FromWorker>) {
  if (data.type === 'progress') {
    state = { step: 'loading', received: data.received };
    renderModel();
    return;
  }
  if (data.type === 'starting') {
    state = { step: 'starting' };
    if (!oneThread) startTimer = setTimeout(restartWithOneThread, START_LIMIT);
  }
  if (data.type === 'failed' || data.type === 'ready') clearTimeout(startTimer);
  if (data.type === 'failed') {
    state = { step: 'failed', reason: data.reason };
    console.error('Model failed to load:', data.detail);
  }
  if (data.type === 'ready') {
    state = { step: 'ready' };
    for (const t of tickets) if (!t.routing) post({ type: 'classify', id: t.id, text: t.text });
  }
  if (data.type === 'scores' || data.type === 'error') {
    const ticket = tickets.find((t) => t.id === data.id);
    if (!ticket) return;
    if (data.type === 'error') ticket.error = data.detail;
    else Object.assign(ticket, { routing: route(data.scores, model), truncated: data.truncated, ms: data.ms, error: undefined });
    if (!ticket.sample) announce(ticket);
    renderInbox();
    return;
  }
  renderModel();
  renderInbox();
}

function announce(ticket: Ticket) {
  const best = ticket.routing?.guesses[0];
  element('announcer').textContent = !best
    ? 'Your message could not be routed.'
    : ticket.routing!.queue === 'auto'
      ? `Routed to ${categoryName(best.label)}, ${percent(best.confidence)} confident.`
      : `Sent to a human. Best guess: ${categoryName(best.label)}, ${percent(best.confidence)} confident.`;
}

function renderModel() {
  const bar = element('model');
  const failures = {
    download: 'The model didn’t finish downloading. Check your connection and try again.',
    damaged: 'The downloaded model was damaged, so it wasn’t used. Try downloading it again.',
    start: 'This browser couldn’t start the model. It needs about 600 MB of free memory, so closing other tabs may help. Older phones may not manage it.',
  };
  bar.dataset.step = state.step;
  if (state.step === 'idle') {
    bar.replaceChildren(
      h('p', {}, h('strong', {}, 'Tickets are waiting to be routed.'), ` The model runs on your device, so messages never leave it. It’s a one-time ${size} download.`),
      h('button', { class: 'primary', onclick: loadModel }, `Download model (${size})`),
    );
  } else if (state.step === 'loading') {
    // Update in place: rebuilding the bar many times a second would make it flicker.
    let meter = bar.querySelector('progress');
    if (!meter) {
      meter = h('progress', { max: model.bytes, 'aria-label': 'Model download' });
      bar.replaceChildren(h('p', { class: 'figure' }), meter);
    }
    meter.value = state.received;
    bar.querySelector('p')!.textContent = state.received
      ? `Downloading model: ${megabytes(state.received)} of ${size}`
      : 'Looking for the model on this device…';
  } else if (state.step === 'starting') {
    bar.replaceChildren(h('p', {}, 'Starting the model…'));
  } else if (state.step === 'ready') {
    bar.replaceChildren(h('p', {}, 'Model running on this device. Your messages stay here and disappear when you close the page.'));
  } else {
    bar.replaceChildren(h('p', { role: 'alert' }, failures[state.reason]), h('button', { class: 'primary', onclick: loadModel }, 'Try again'));
  }
}

/** Confidence bar with a notch at the cut-off: left of the notch goes to a human. */
function gauge(routing: Routing) {
  const { confidence } = routing.guesses[0];
  return h('span', { class: `gauge ${routing.queue}`, 'aria-hidden': true, style: `--value:${confidence};--cutoff:${model.cutoff}` });
}

function statusLine(t: Ticket): (Node | string)[] {
  if (t.error) return [h('span', { class: 'tag human' }, 'Couldn’t be routed')];
  if (t.assigned) return [h('span', { class: 'tag auto' }, categoryName(t.assigned)), h('span', { class: 'by' }, 'chosen by you')];
  if (!t.routing) return [h('span', { class: 'tag' }, state.step === 'ready' ? 'Routing…' : 'Waiting for model')];
  const [best] = t.routing.guesses;
  return [
    h('span', { class: `tag ${t.routing.queue}` }, t.routing.queue === 'auto' ? categoryName(best.label) : 'Needs a human'),
    gauge(t.routing),
    h('span', { class: 'figure' }, percent(best.confidence)),
  ];
}

function renderInbox() {
  const focused = document.activeElement?.getAttribute('data-ticket');
  const counts = { all: tickets.length, human: tickets.filter(needsHuman).length, routed: tickets.filter(isRouted).length };
  for (const button of document.querySelectorAll<HTMLButtonElement>('#filters button')) {
    const key = button.dataset.filter as Filter;
    button.setAttribute('aria-pressed', String(key === filter));
    button.querySelector('.figure')!.textContent = String(counts[key]);
  }
  const visible = tickets.filter(shows[filter]);
  const empty = {
    all: 'No tickets yet.',
    human: state.step === 'ready' ? 'Nothing is waiting for a human.' : 'Unsure tickets will appear here once the model is running.',
    routed: 'Routed tickets will appear here once the model is running.',
  };
  element('tickets').replaceChildren(
    ...(visible.length
      ? visible.map((t) =>
          h('li', {},
            h('button', { class: 'ticket', 'data-ticket': t.id, 'aria-current': t.id === selected && 'true', onclick: () => open(t.id) },
              h('span', { class: 'text' }, t.text),
              h('span', { class: 'status' }, ...statusLine(t)),
            ),
          ),
        )
      : [h('li', { class: 'empty' }, empty[filter])]),
  );
  if (focused) document.querySelector<HTMLElement>(`[data-ticket="${focused}"]`)?.focus();
  renderDetail();
}

function open(id: number) {
  selected = id;
  readingOnPhone = true;
  renderInbox();
  if (matchMedia('(max-width: 800px)').matches) element('back').focus();
}

function assign(ticket: Ticket, label: string | undefined) {
  ticket.assigned = label;
  renderInbox();
  element('detail').focus();
}

function renderDetail() {
  element('inbox').classList.toggle('reading', readingOnPhone);
  const t = tickets.find((ticket) => ticket.id === selected);
  const body = element('detail');
  // Other tickets finishing must not rebuild this panel and reset a menu someone is using.
  const now = JSON.stringify([t?.id, t?.assigned, t?.error, t?.ms, state.step === 'ready']);
  if (now === shownDetail) return;
  shownDetail = now;
  if (!t) return body.replaceChildren(h('p', { class: 'empty' }, 'Choose a ticket to read it.'));

  const parts: Node[] = [
    h('p', { class: 'origin' }, t.sample ? 'Sample ticket, written for this demo' : 'Your message'),
    h('blockquote', {}, t.text),
  ];
  if (t.error) {
    parts.push(h('p', { role: 'alert' }, 'The model couldn’t read this message. Try sending it again.'));
  } else if (!t.routing) {
    parts.push(h('p', { class: 'note' }, state.step === 'ready' ? 'Routing…' : 'This ticket will be routed as soon as the model is running.'));
  } else {
    const { guesses, queue } = t.routing;
    const [best] = guesses;
    const human = queue === 'human';
    const [confidence, cutoff] = againstCutoff(best.confidence, model.cutoff);
    parts.push(
      h('h2', {}, t.assigned ? categoryName(t.assigned) : human ? 'Needs a human' : categoryName(best.label)),
      h('p', { class: 'note' },
        t.assigned
          ? `You chose this category. The model’s best guess was ${categoryName(best.label)}, at ${percent(best.confidence)} confidence.`
          : human
            ? `The model is ${confidence} confident in its best guess. Below ${cutoff}, a person decides.`
            : `Routed automatically: the model is ${confidence} confident, and the cut-off is ${cutoff}.`),
      h('div', { class: 'wide-gauge' }, gauge(t.routing)),
      h('h3', {}, human && !t.assigned ? 'Choose a category' : 'The model’s top three'),
      h('ol', { class: 'guesses' },
        ...guesses.map((g) =>
          h('li', {},
            human && !t.assigned
              ? h('button', { onclick: () => assign(t, g.label) }, categoryName(g.label))
              : h('span', {}, categoryName(g.label)),
            h('span', { class: 'figure' }, percent(g.confidence)),
          ),
        ),
      ),
    );
    if (t.assigned) {
      parts.push(h('button', { onclick: () => assign(t, undefined) }, 'Undo my choice'));
    } else {
      // Moving needs its own button: a select changes on every arrow key, before the person has decided.
      const move = h('button', { disabled: true, onclick: () => assign(t, picker.value) }, 'Move ticket');
      const picker: HTMLSelectElement = h('select', { id: 'other', onchange: () => (move.disabled = false) },
        h('option', { value: '', selected: true, disabled: true }, 'All 77 categories'),
        ...categories.map(([label, name]) => h('option', { value: label }, name)),
      );
      parts.push(h('div', { class: 'other' }, h('label', { for: 'other' }, human ? 'Something else' : 'Wrong category?'), picker, move));
    }
    if (t.truncated) parts.push(h('p', { class: 'note' }, `This message is long, so the model read only the first ${model.maxTokens} tokens (roughly 90 words).`));
    if (t.ms) parts.push(h('p', { class: 'note figure' }, `${human ? 'Read' : 'Routed'} in ${(t.ms / 1000).toFixed(2)} seconds on this device`));
  }
  body.replaceChildren(...parts);
}

function submit(event: Event) {
  event.preventDefault();
  const box = element<HTMLTextAreaElement>('message');
  const text = box.value.trim();
  if (!text) return box.focus();
  const ticket: Ticket = { id: nextId++, text, sample: false };
  tickets.unshift(ticket);
  selected = ticket.id;
  readingOnPhone = true;
  filter = 'all';
  box.value = '';
  if (state.step === 'ready') post({ type: 'classify', id: ticket.id, text });
  else loadModel(); // everything still waiting is routed once the model is ready
  renderInbox();
}

function showPage() {
  const results = location.hash === '#results';
  element('inbox').hidden = results;
  element('results').hidden = !results;
  document.title = results ? 'Results | Ticket triage' : 'Ticket triage';
  for (const link of document.querySelectorAll('nav a')) {
    if (link.getAttribute('href') === (results ? '#results' : '#inbox')) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  scrollTo(0, 0);
}

element('compose').addEventListener('submit', submit);
element<HTMLTextAreaElement>('message').maxLength = LIMIT;
element('message').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) submit(event);
});
element('filters').addEventListener('click', (event) => {
  const key = (event.target as HTMLElement).closest('button')?.dataset.filter;
  if (!key) return;
  filter = key as Filter;
  renderInbox();
});
element('back').addEventListener('click', () => {
  readingOnPhone = false;
  renderInbox();
  document.querySelector<HTMLElement>(`[data-ticket="${selected}"]`)?.focus();
});
addEventListener('hashchange', showPage);

renderResults(element('results'));
renderModel();
renderInbox();
showPage();
// A returning visitor already has the model, so start without asking for a download.
// Inside a promise chain, because merely touching `caches` throws where storage is blocked.
Promise.resolve()
  .then(() => caches.open('ticket-triage-models'))
  .then((cache) => cache.match(`/cached-model/${model.sha256}`))
  .then((saved) => saved && loadModel())
  .catch(() => undefined);
