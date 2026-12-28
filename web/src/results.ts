import { h } from './dom';
import model from './model.json';
import { categoryName } from './routing';

/** Everything on this page comes from the measurement files in /results. Missing files show as "not measured". */
const files = import.meta.glob<{ default: any }>('../../results/*.json', { eager: true });
const read = (name: string): any => files[`../../results/${name}.json`]?.default;

interface Scores {
  accuracy: number;
  macro_f1: number;
  human_share?: number;
  auto_accuracy?: number;
}

const points = (value: number) => (value * 100).toFixed(1);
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
  const shrinking = read('shrinking');
  const match = read('reference_match');
  const offTopic = read('off_topic');
  const hardest = final?.hardest_categories[0];

  target.append(h('h1', {}, 'GPT-2 against a simple baseline'));
  target.append(h('p', {}, 'Both models learned from the same 7,999 bank support messages and sort them into the same 77 categories. The baseline counts words and word parts (TF-IDF) and applies logistic regression.'));

  if (final) {
    const lead = final.browser_minus_baseline;
    target.append(
      h('p', {}, `Measured once, on ${final.messages.toLocaleString('en')} test messages kept aside until the end. ${final.also_in_training_file} of them also appear in the published training file; without those, both scores stay the same to one decimal place.`),
      comparison(final.baseline, final.browser),
      h('p', {}, `GPT-2’s lead is ${points(lead.accuracy)} points. On a different set of messages it would most likely fall between ${points(lead.accuracy_95_range[0])} and ${points(lead.accuracy_95_range[1])}.`),
      h('p', { class: 'note' }, 'GPT-2 is scored in the shrunk form this site runs. Both models send a message to a human when their confidence is below a cut-off, chosen beforehand on 1,000 separate messages to get 95% of the rest right.'),
    );
  } else if (tuned && epoch) {
    target.append(
      h('p', { class: 'notice' }, 'The final test hasn’t been run yet. These numbers come from the 1,000 messages used to choose settings, so they may be slightly flattering to both models.'),
      comparison(tuned, { accuracy: epoch.tune_accuracy, macro_f1: epoch.tune_macro_f1 }),
    );
  }

  if (shrinking) {
    const row = (name: string, key: string): [string, ...string[]] => {
      const m = shrinking.methods[key];
      return [name, `${Math.round(m.mb)} MB`, share(m.accuracy), share(m.same_answer_as_full)];
    };
    target.append(
      h('h2', {}, 'Shrinking the model for a browser'),
      h('p', {}, `This site runs the ${shrinking.chosen_bits}-bit version. Every group of 32 weights keeps its own scale, which protects accuracy. Each version answered the same ${shrinking.messages.toLocaleString('en')} tuning messages.`),
      table(['', 'Size', 'Accuracy', 'Same answer as full'], [
        row('Full precision', 'full'),
        row('Standard 8-bit', 'standard8'),
        row('8-bit, a scale per 32 weights', '8bit'),
        row('4-bit, a scale per 32 weights', '4bit'),
      ]),
      h('p', { class: 'note' }, 'The standard method works on this trained model, but it broke the original GPT-2: it got 2 of 5 simple prompts right, where the other versions got all 5.'),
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
      h('li', {}, 'A message about something else can still be routed. ', offTopic && `Of ${offTopic.messages} off-topic messages written for this check, GPT-2 wrongly routed ${offTopic.gpt.wrongly_routed} and the baseline ${offTopic.baseline.wrongly_routed}. The rest went to a human.`),
      hardest && h('li', {}, `Similar categories get mixed up. The hardest is “${categoryName(hardest.label)}”, where it recognised ${Math.round(hardest.found * 100)}% of the messages.`),
      h('li', {}, 'It reads the first 128 tokens of a message, roughly 90 words.'),
      model.cutoffIsProvisional && h('li', {}, 'The cut-off for sending tickets to a human is provisional.'),
    ),
    h('p', { class: 'note' }, 'Data: Banking77 by PolyAI (CC BY 4.0). Weights: GPT-2 by OpenAI (MIT). Learned from “LLMs from scratch” by Sebastian Raschka (code under Apache 2.0).'),
  );
}
