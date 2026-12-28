/** Turning raw model scores into a routing decision. No browser or model code here. */

export interface Guess {
  label: string;
  confidence: number;
}

export interface Routing {
  guesses: Guess[]; // best first
  queue: 'auto' | 'human';
}

export function confidences(scores: ArrayLike<number>, temperature: number): number[] {
  const scaled = Array.from(scores, (s) => s / temperature);
  const top = Math.max(...scaled);
  const powers = scaled.map((s) => Math.exp(s - top));
  const sum = powers.reduce((a, b) => a + b, 0);
  return powers.map((p) => p / sum);
}

export function route(
  scores: ArrayLike<number>,
  rule: { labels: string[]; temperature: number; cutoff: number },
): Routing {
  if (scores.length !== rule.labels.length) throw new Error('Model and category list do not match');
  const guesses = confidences(scores, rule.temperature)
    .map((confidence, i) => ({ label: rule.labels[i], confidence }))
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, 3);
  return { guesses, queue: guesses[0].confidence >= rule.cutoff ? 'auto' : 'human' };
}

const KEEP_CASE: Record<string, string> = { atm: 'ATM', pin: 'PIN', apple: 'Apple', google: 'Google' };

/** "reverted_card_payment?" becomes "Reverted card payment". */
export function categoryName(label: string): string {
  const words = label.replace(/\?$/, '').toLowerCase().split('_').map((w) => KEEP_CASE[w] ?? w);
  const text = words.join(' ').replace('Apple pay', 'Apple Pay').replace('Google pay', 'Google Pay');
  return text[0].toUpperCase() + text.slice(1);
}

/** Confidence next to the cut-off, with a decimal when rounding would make them look equal. */
export function againstCutoff(confidence: number, cutoff: number): [string, string] {
  if (percent(confidence) !== percent(cutoff)) return [percent(confidence), percent(cutoff)];
  // Round away from the cut-off, so the text never contradicts the decision.
  const tenths = confidence >= cutoff ? Math.ceil(confidence * 1000) : Math.floor(confidence * 1000);
  const line = confidence >= cutoff ? Math.floor(cutoff * 1000) : Math.ceil(cutoff * 1000);
  return [`${(tenths / 10).toFixed(1)}%`, `${(line / 10).toFixed(1)}%`];
}

/** Never shows 100%, because the model is never certain. */
export function percent(value: number): string {
  if (value > 0.99) return 'over 99%';
  if (value < 0.01) return 'under 1%';
  return `${Math.round(value * 100)}%`;
}
