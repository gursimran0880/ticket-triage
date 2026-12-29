import '@fontsource-variable/inter';
import '@fontsource-variable/newsreader/opsz.css';
import '@fontsource/dm-mono/latin-400.css';
import '@fontsource/reenie-beanie/latin.css';
import './style.css';
import { addHandwriting, lightUp } from './band';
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
let selected: number | undefined; // the open ticket

/** The parts of a ticket on the page. Kept between renders, so a finishing ticket never resets a menu someone is using. */
interface Row {
  item: HTMLLIElement;
  button: HTMLButtonElement;
  status: HTMLElement;
  answer?: HTMLElement;
  shown?: string;
}
const rows = new Map<number, Row>();

const START_LIMIT = 20_000; // ms
let worker = startWorker();
let workerBroken = false;
let startTimer: ReturnType<typeof setTimeout> | undefined;
let oneThread = false;
const post = (message: ToWorker) => worker.postMessage(message);
const element = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const needsHuman = (t: Ticket) => t.routing?.queue === 'human' && !t.assigned;
const isRouted = (t: Ticket) => Boolean(t.assigned) || t.routing?.queue === 'auto';
const shows: Record<Filter, (t: Ticket) => boolean> = { all: () => true, human: needsHuman, routed: isRouted };

function loadModel() {
  if (state.step !== 'idle' && state.step !== 'failed') return;
  if (workerBroken) {
    worker.terminate();
    worker = startWorker();
    workerBroken = false;
  }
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
    workerBroken = true;
    if (state.step === 'idle') return; // nobody has asked for the model yet, and asking starts a new worker
    // Before the model starts, the likely cause is the connection: the worker's own script didn't arrive.
    state = { step: 'failed', reason: state.step === 'loading' ? 'download' : 'start' };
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
  const results = (kind: string) => h('a', { class: `button ${kind}`, href: '#results' }, 'See the results');
  const fill = (about: Node[], ...actions: Node[]) =>
    bar.replaceChildren(h('div', { class: 'about' }, ...about), h('div', { class: 'actions' }, ...actions));

  bar.dataset.step = state.step;
  element('promise').textContent =
    state.step === 'ready'
      ? 'Your messages stay here and disappear when you close the page.'
      : 'The model runs on your device, so messages never leave it.';
  if (state.step === 'idle') {
    fill(
      [h('p', {}, 'Download the model once'), h('p', { class: 'note' }, `It’s ${size}, kept in your browser for next time.`)],
      results('ghost'),
      h('button', { onclick: loadModel }, `Download model (${size})`),
    );
  } else if (state.step === 'loading') {
    // Update in place: rebuilding the bar many times a second would make it flicker.
    let meter = bar.querySelector('progress');
    if (!meter) {
      meter = h('progress', { max: model.bytes, 'aria-label': 'Model download' });
      fill([h('p', { class: 'figure' }), meter], results('ghost'));
    }
    meter.value = state.received;
    bar.querySelector('p')!.textContent = state.received
      ? `Downloading model: ${megabytes(state.received)} of ${size}`
      : 'Looking for the model on this device…';
  } else if (state.step === 'starting') {
    fill([h('p', {}, 'Starting the model…')], results('ghost'));
  } else if (state.step === 'ready') {
    fill([h('p', {}, 'Model running on this device'), h('p', { class: 'note' }, `Fine-tuned from GPT-2 and shrunk to ${size}.`)], results(''));
  } else {
    fill([h('p', { role: 'alert' }, failures[state.reason])], results('ghost'), h('button', { onclick: loadModel }, 'Try again'));
  }
}

/** Where the confidence falls against the cut-off. The sentence above it says the same in words. */
function rail({ guesses }: Routing) {
  return h('div', { class: 'rail', 'aria-hidden': true, style: `--value:${guesses[0].confidence};--cutoff:${model.cutoff}` },
    h('div', {}, h('p', { class: 'label' }, `Cut-off ${percent(model.cutoff)}`)),
    h('div', { class: 'ends' }, h('span', { class: 'label' }, 'Needs a human'), h('span', { class: 'label' }, 'Routed')),
  );
}

/** What the row says: the kind of dot, where the ticket went, and how sure the model was. */
function summary(t: Ticket): [kind: string, where: string, figure: string] {
  if (t.error) return ['human', 'Couldn’t be routed', ''];
  if (t.assigned) return ['routed', categoryName(t.assigned), 'your choice'];
  if (!t.routing) return ['waiting', state.step === 'ready' ? 'Routing…' : 'Waiting for model', ''];
  const [best] = t.routing.guesses;
  return t.routing.queue === 'human'
    ? ['human', 'Needs a human', percent(best.confidence)]
    : ['routed', categoryName(best.label), percent(best.confidence)];
}

function createRow(t: Ticket): Row {
  const status = h('span', { class: 'status' });
  const button = h('button', { class: 'ticket', 'data-ticket': t.id, onclick: () => toggle(t.id) },
    h('span', { class: 'line' }, h('span', { class: 'text' }, t.text), status));
  const row: Row = { item: h('li', {}, button), button, status };
  rows.set(t.id, row);
  return row;
}

function renderTicket(t: Ticket) {
  const row = rows.get(t.id) ?? createRow(t);
  const [kind, where, figure] = summary(t);
  row.item.className = kind;
  row.status.replaceChildren(h('span', { class: 'where' }, where), h('span', { class: 'figure' }, figure));
  const isOpen = t.id === selected;
  row.button.setAttribute('aria-expanded', String(isOpen));
  if (!isOpen) {
    row.answer?.remove();
    row.answer = row.shown = undefined;
    return row.item;
  }
  if (!row.answer) row.item.append((row.answer = h('div', { id: 'detail', class: 'answer', tabindex: -1, role: 'group', 'aria-label': 'Answer' })));
  const now = JSON.stringify([t.assigned, t.error, t.ms, state.step === 'ready']);
  if (now !== row.shown) row.answer.replaceChildren(...answerTo(t));
  row.shown = now;
  return row.item;
}

function renderInbox() {
  const counts = { all: tickets.length, human: tickets.filter(needsHuman).length, routed: tickets.filter(isRouted).length };
  for (const button of document.querySelectorAll<HTMLButtonElement>('#filters button')) {
    const key = button.dataset.filter as Filter;
    button.setAttribute('aria-pressed', String(key === filter));
    button.querySelector('.figure')!.textContent = String(counts[key]);
  }
  // The open ticket stays in view even when a choice moves it to the other queue.
  const items = tickets.filter((t) => shows[filter](t) || t.id === selected).map(renderTicket);
  const empty = {
    all: 'No tickets yet.',
    human: state.step === 'ready' ? 'Nothing is waiting for a human.' : 'Unsure tickets will appear here once the model is running.',
    routed: 'Routed tickets will appear here once the model is running.',
  };
  if (!items.length) items.push(h('li', { class: 'empty' }, empty[filter]));
  const list = element('tickets');
  if (items.length !== list.children.length || items.some((item, i) => item !== list.children[i])) {
    const focused = list.contains(document.activeElement) ? (document.activeElement as HTMLElement) : undefined;
    list.replaceChildren(...items);
    focused?.focus({ preventScroll: true });
  }
  const open = tickets.find((t) => t.id === selected);
  lightUp(open?.assigned ?? open?.routing?.guesses[0].label);
}

function toggle(id: number) {
  const { button } = rows.get(id)!;
  const before = button.getBoundingClientRect().top;
  selected = selected === id ? undefined : id;
  renderInbox();
  // Another ticket closing above must not move this one from under the pointer.
  const moved = button.getBoundingClientRect().top - before;
  if (moved) scrollBy(0, moved);
}

function assign(ticket: Ticket, label: string | undefined) {
  ticket.assigned = label;
  renderInbox();
  element('detail').focus({ preventScroll: true });
}

function answerTo(t: Ticket): Node[] {
  const origin = t.sample && 'Sample ticket, written for this demo.';
  if (t.error) return [h('p', { role: 'alert' }, 'The model couldn’t read this message. Try sending it again.')];
  if (!t.routing) {
    return [
      h('div', { class: 'top' },
        h('p', { class: 'decision' }, state.step === 'ready' ? 'Routing…' : 'Waiting for the model'),
        state.step !== 'ready' && h('p', { class: 'note' }, 'This ticket will be routed as soon as the model is running.')),
      ...(origin ? [h('p', { class: 'note' }, origin)] : []),
    ];
  }
  const { guesses, queue } = t.routing;
  const [best] = guesses;
  const human = queue === 'human';
  const choosing = human && !t.assigned;
  const [confidence, cutoff] = againstCutoff(best.confidence, model.cutoff);
  const parts: Node[] = [
    h('div', { class: 'top' },
      h('p', { class: 'decision' }, t.assigned ? categoryName(t.assigned) : human ? 'Needs a human' : categoryName(best.label)),
      h('p', { class: 'note' },
        t.assigned
          ? `You chose this category. The model’s best guess was ${categoryName(best.label)}, at ${percent(best.confidence)} confidence.`
          : human
            ? `The model is ${confidence} confident in its best guess. Below ${cutoff}, a person decides.`
            : `Routed automatically: the model is ${confidence} confident, and the cut-off is ${cutoff}.`)),
    rail(t.routing),
    h('div', { class: `guesses ${choosing ? 'choices' : ''}` },
      h('p', { class: 'strong' }, choosing ? 'Choose a category' : 'The model’s top three'),
      ...guesses.map((g) => {
        const words = [h('span', {}, categoryName(g.label)), h('span', { class: 'figure' }, percent(g.confidence))];
        return choosing ? h('button', { onclick: () => assign(t, g.label) }, ...words) : h('p', { class: 'note' }, ...words);
      })),
  ];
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
  const time = t.ms && `${human ? 'Read' : 'Routed'} in ${(t.ms / 1000).toFixed(2)} seconds on this device.`;
  if (origin || time) parts.push(h('p', { class: 'note figure' }, [origin, time].filter(Boolean).join(' ')));
  return parts;
}

function submit(event: Event) {
  event.preventDefault();
  const box = element<HTMLTextAreaElement>('message');
  const text = box.value.trim();
  if (!text) return box.focus();
  const ticket: Ticket = { id: nextId++, text, sample: false };
  tickets.unshift(ticket);
  selected = ticket.id;
  filter = 'all';
  box.value = '';
  if (state.step === 'ready') post({ type: 'classify', id: ticket.id, text });
  else loadModel(); // everything still waiting is routed once the model is ready
  renderInbox();
  // The answer appears in the list below, so take the visitor there.
  const { button } = rows.get(ticket.id)!;
  element('detail').focus({ preventScroll: true });
  button.scrollIntoView({ block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
}

function showPage() {
  const results = location.hash === '#results';
  element('inbox').hidden = results;
  element('results').hidden = !results;
  element('model').hidden = results;
  element('try').hidden = !results;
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
  if (!tickets.some((t) => t.id === selected && shows[filter](t))) selected = undefined;
  renderInbox();
});
addEventListener('hashchange', showPage);

renderResults(element('results'));
for (const band of document.querySelectorAll('.band')) addHandwriting(band);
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
