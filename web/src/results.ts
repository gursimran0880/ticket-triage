import { h } from './dom';
import model from './model.json';

/** Everything on this page comes from the measurement files in /results. Missing files show as "not measured". */
const files = import.meta.glob<{ default: any }>('../../results/*.json', { eager: true });
const read = (name: string): any => files[`../../results/${name}.json`]?.default;

interface Scores {
  accuracy: number;
  macro_f1: number;
  human_share?: number;
  auto_accuracy?: number;
}

const share = (value?: number) => (value === undefined || value === null ? 'Not measured' : `${(value * 100).toFixed(1)}%`);

function table(head: string[], rows: [string, ...string[]][], best: (row: number) => number | undefined = () => undefined) {
  return h('div', { class: 'scroll' },
    h('table', {},
      h('thead', {}, h('tr', {}, ...head.map((text) => h('th', { scope: 'col' }, text)))),
      h('tbody', {},
        ...rows.map(([name, ...cells], r) =>
          h('tr', {}, h('th', { scope: 'row' }, name), ...cells.map((c, i) => h('td', { class: best(r) === i && 'best' }, c))),
        ),
      ),
    ),
  );
}

function comparison(baseline: Scores, gpt: Scores) {
  const rows: [string, keyof Scores, 1 | -1][] = [
    ['Accuracy', 'accuracy', 1],
    ['Macro F1', 'macro_f1', 1],
    ['Sent to a human', 'human_share', -1],
    ['Accuracy on tickets it handled alone', 'auto_accuracy', 1],
  ];
  return table(
    ['', 'Baseline', 'GPT-2'],
    rows.map(([name, key]) => [name, share(baseline[key]), share(gpt[key])]),
    (r) => {
      const [, key, direction] = rows[r];
      const [a, b] = [baseline[key], gpt[key]];
      if (a === undefined || b === undefined || share(a) === share(b)) return undefined;
      return (b - a) * direction > 0 ? 1 : 0;
    },
  );
}

export function renderResults(target: HTMLElement) {
  const final = read('final_test');
  const tuned = read('baseline_tuning')?.chosen;
  const run = read(`training_${model.run}`);
  const epoch = run?.history.find((e: any) => e.tune_accuracy === run.best_tune_accuracy);
  const spike = read('browser_spike');
  const match = read('reference_match');

  target.append(h('h1', {}, 'GPT-2 against a simple baseline'));
  target.append(h('p', {}, 'Both models learned from the same 7,999 bank support messages and sort them into the same 77 categories. The baseline counts words and word parts (TF-IDF) and applies logistic regression.'));

  if (final) {
    target.append(
      h('p', {}, `Measured once, on ${final.messages.toLocaleString('en')} test messages neither model had seen.`),
      comparison(final.baseline, final.browser),
      h('p', { class: 'note' }, 'GPT-2 is scored in the shrunk form this site runs.'),
    );
  } else if (tuned && epoch) {
    target.append(
      h('p', { class: 'notice' }, 'The final test hasn’t been run yet. These numbers come from the 1,000 messages used to choose settings, so they may be slightly flattering to both models.'),
      comparison(tuned, { accuracy: epoch.tune_accuracy, macro_f1: epoch.tune_macro_f1 }),
    );
  }

  if (spike) {
    const s = spike.shrinking;
    const row = (name: string, key: string): [string, ...string[]] => [name, `${Math.round(s[key].mb)} MB`, share(s[key].error), `${s[key].right_words} of 5`];
    target.append(
      h('h2', {}, 'Shrinking the model for a browser'),
      h('p', {}, 'The standard way to shrink a model broke GPT-2, so this one stores a separate scale for every 32 weights. These checks used the original GPT-2, before it learned the support categories.'),
      table(['', 'Size', 'Score error', 'Right answers'], [
        row('Full precision', 'full_precision'),
        row('Standard 8-bit', 'standard_dynamic_int8'),
        row('8-bit, a scale per 32 weights', 'block_8bit'),
        row('4-bit, a scale per 32 weights', 'block_4bit'),
      ]),
      h('p', { class: 'note' }, 'Score error is the average change in the model’s scores, relative to how widely they are spread.'),
    );
  }

  if (match?.passed) {
    target.append(
      h('h2', {}, 'Is it really GPT-2?'),
      h('p', {}, 'The model is written from scratch in PyTorch and loads OpenAI’s published 124M weights. Its output matches the Hugging Face version at every layer, to within rounding error.'),
    );
  }

  target.append(
    h('h2', {}, 'Limits'),
    h('ul', {},
      h('li', {}, 'It knows banking topics in English only, and every message gets one of 77 categories.'),
      h('li', {}, 'A message about something else can still be routed with high confidence. The cut-off catches unsure guesses, not every wrong one.'),
      h('li', {}, 'It reads the first 128 tokens of a message, roughly 90 words.'),
      model.cutoffIsProvisional && h('li', {}, 'The cut-off for sending tickets to a human is provisional.'),
    ),
    h('p', { class: 'note' }, 'Data: Banking77 by PolyAI (CC BY 4.0). Weights: GPT-2 by OpenAI (MIT). Learned from “LLMs from scratch” by Sebastian Raschka (code under Apache 2.0).'),
  );
}
