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

function table(head: string[], rows: [string, ...string[]][], best: (row: number, column: number) => boolean = () => false, kind = '') {
  return h('div', { class: 'scroll' },
    h('table', { class: kind },
      h('thead', {}, h('tr', {}, ...head.map((text) => h('th', { scope: 'col' }, text)))),
      h('tbody', {},
        ...rows.map(([name, ...cells], r) =>
          h('tr', {}, h('th', { scope: 'row' }, name), ...cells.map((c, i) => h('td', { class: best(r, i) && 'best' }, c))),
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
    ['', 'Baseline', 'Fine-tuned'],
    rows.map(([name, key]) => [name, share(baseline[key]), share(gpt[key])]),
    (r, column) => {
      const [, key, direction] = rows[r];
      const [a, b] = [baseline[key], gpt[key]];
      if (a === undefined || b === undefined || share(a) === share(b)) return false;
      return column === ((b - a) * direction > 0 ? 1 : 0);
    },
    'big',
  );
}

const note = (text: string) => h('p', { class: 'note' }, text);
const opener = (title: string, intro?: string) => h('div', { class: 'opener' }, h('h2', {}, title), intro && h('p', {}, intro));
const finding = (...parts: Node[]) => h('section', { class: 'finding' }, ...parts);
const split = (title: string, ...parts: Node[]) => h('section', { class: 'split' }, h('h2', {}, title), h('div', {}, ...parts));

/** The lead and its likely range, on a line from no lead to four points. */
function interval(lead: number, low: number, high: number) {
  const at = (value: number, kind: string, text?: string) =>
    h(text === undefined ? 'div' : 'span', { class: kind, style: `--at:${value}` }, text);
  const say = (value: number) => value.toFixed(1);
  const label = `Our model’s lead over the baseline in points: ${say(lead)}, with a likely range from ${say(low)} to ${say(high)}. Zero would mean no difference.`;
  return h('div', { class: 'interval', role: 'img', 'aria-label': label },
    h('div', { class: 'axis' }),
    ...[0, 1, 2, 3, 4].map((v) => at(v, 'tick')),
    h('div', { class: 'range', style: `--at:${low};--span:${high - low}` }),
    at(lead, 'dot'),
    at(low, 'above', say(low)), at(lead, 'main', say(lead)), at(high, 'above', say(high)),
    at(0, 'below first', 'No lead'), at(1, 'below', '1'), at(2, 'below', '2'), at(3, 'below', '3'), at(4, 'below last', '4 points'),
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

  const scores = final ? { baseline: final.baseline, ours: final.browser } : tuned && epoch && { baseline: tuned, ours: { accuracy: epoch.tune_accuracy, macro_f1: epoch.tune_macro_f1 } };

  target.append(
    h('div', { class: 'band' },
      h('div', { class: 'copy' },
        h('p', { class: 'label' }, 'Ticket triage'),
        h('h1', {}, 'Our fine-tuned model against a simple baseline'),
        scores && h('p', { class: 'lead' }, `Our model got ${share(scores.ours.accuracy)} right. The baseline got ${share(scores.baseline.accuracy)}.`),
        h('p', { class: 'about' }, 'Our model starts from OpenAI’s GPT-2 and is fine-tuned on 7,999 bank support messages. The baseline learned from the same messages by counting words and word parts (TF-IDF, then logistic regression). Both sort messages into the same 77 categories.'))),
  );
  const findings = h('div', { class: 'column findings' });
  target.append(findings);

  if (final) {
    const { accuracy, accuracy_95_range: [low, high] } = final.browser_minus_baseline;
    findings.append(
      finding(
        opener('The final test', `Measured once, on ${final.messages.toLocaleString('en')} test messages kept aside until the end.`),
        comparison(final.baseline, final.browser),
        h('div', { class: 'pair' },
          note('Our model is scored in the shrunk form this site runs. Both models send a message to a human when their confidence is below a cut-off, chosen beforehand on 1,000 separate messages to get 95% of the rest right.'),
          note(`The published training file also contains ${final.also_in_training_file} of the test messages. Without those, both scores stay the same to one decimal place.`))),
      split(`Our model leads by ${points(accuracy)} points`,
        interval(accuracy * 100, low * 100, high * 100),
        note(`On a different set of messages the lead would most likely fall between ${points(low)} and ${points(high)} points.`)),
    );
  } else if (scores) {
    findings.append(
      finding(
        opener('Results so far', 'The final test hasn’t been run yet. These numbers come from the 1,000 messages used to choose settings, so they may be slightly flattering to both models.'),
        comparison(scores.baseline, scores.ours)),
    );
  }

  if (shrinking) {
    const row = (name: string, key: string): [string, ...string[]] => {
      const m = shrinking.methods[key];
      return [name, `${Math.round(m.mb)} MB`, share(m.accuracy), share(m.same_answer_as_full)];
    };
    findings.append(
      finding(
        opener('Shrinking the model for a browser', `This site runs the ${shrinking.chosen_bits}-bit version. Every group of 32 weights keeps its own scale, which protects accuracy. Each version answered the same ${shrinking.messages.toLocaleString('en')} tuning messages.`),
        table(['', 'Size', 'Accuracy', 'Same as full'], [
          row('Full precision', 'full'),
          row('Standard 8-bit', 'standard8'),
          row('8-bit, a scale per 32 weights', '8bit'),
          row('4-bit, a scale per 32 weights', '4bit'),
        ], (r) => r === (shrinking.chosen_bits === 4 ? 3 : 2), 'wide'),
        note('The standard method works on our fine-tuned model, but it broke the original GPT-2 we started from: that got 2 of 5 simple prompts right, where the other versions got all 5.')),
    );
  }

  if (match?.passed) {
    findings.append(
      split('Where the model comes from',
        h('p', {}, 'The model code is written from scratch in PyTorch and starts from OpenAI’s published GPT-2 weights (124M). Before fine-tuning, its output matched the Hugging Face version of GPT-2 at every layer, to within rounding error. Fine-tuning then taught it the 77 categories.')),
    );
  }

  findings.append(
    finding(
      opener('Limits'),
      h('ul', { class: 'limits' },
        h('li', {}, 'It knows banking topics in English only, and every message gets one of 77 categories.'),
        h('li', {}, 'A message about something else can still be routed. ', offTopic && `Of ${offTopic.messages} off-topic messages written for this check, our model wrongly routed ${offTopic.gpt.wrongly_routed} and the baseline ${offTopic.baseline.wrongly_routed}. The rest went to a human.`),
        hardest && h('li', {}, `Similar categories get mixed up. The hardest is “${categoryName(hardest.label)}”, where it recognised ${Math.round(hardest.found * 100)}% of the messages.`),
        h('li', {}, 'It reads the first 128 tokens of a message, roughly 90 words.'),
        model.cutoffIsProvisional && h('li', {}, 'The cut-off for sending tickets to a human is provisional.')),
      note('Data: Banking77 by PolyAI (CC BY 4.0). Starting weights: GPT-2 by OpenAI (MIT). Learned from “LLMs from scratch” by Sebastian Raschka (code under Apache 2.0).')),
  );
}
