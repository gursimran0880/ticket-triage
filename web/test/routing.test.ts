import { describe, expect, test } from 'vitest';
import model from '../src/model.json';
import { againstCutoff, categoryName, confidences, percent, route } from '../src/routing';

const rule = { labels: ['a', 'b', 'c', 'd'], temperature: 1, cutoff: 0.6 };

describe('confidences', () => {
  test('add up to 1 and survive large scores', () => {
    const p = confidences([1000, 999, -1000], 1);
    expect(p.reduce((a, b) => a + b)).toBeCloseTo(1);
    expect(p[0]).toBeCloseTo(0.7311, 4);
  });
  test('temperature changes confidence but not the order', () => {
    expect(confidences([2, 1], 2)[0]).toBeLessThan(confidences([2, 1], 1)[0]);
    expect(confidences([2, 1], 2)[0]).toBeGreaterThan(0.5);
  });
});

describe('route', () => {
  test('sends a confident message automatically, best guess first', () => {
    const r = route([0, 5, 1, 0], rule);
    expect(r.queue).toBe('auto');
    expect(r.guesses.map((g) => g.label).slice(0, 2)).toEqual(['b', 'c']);
    expect(r.guesses).toHaveLength(3);
  });
  test('sends an unsure message to a human', () => {
    expect(route([1, 1, 1, 1], rule).queue).toBe('human');
  });
  test('a confidence exactly at the cut-off is automatic, as in Python', () => {
    expect(route([0, 0], { labels: ['a', 'b'], temperature: 1, cutoff: 0.5 }).queue).toBe('auto');
  });
  test('refuses a model with a different number of categories', () => {
    expect(() => route([1, 2], rule)).toThrow();
  });
});

test('every category has a readable, distinct name', () => {
  const names = model.labels.map(categoryName);
  expect(new Set(names).size).toBe(77);
  expect(names.every((n) => /^[A-Z][A-Za-z ]+$/.test(n))).toBe(true);
  expect(categoryName('reverted_card_payment?')).toBe('Reverted card payment');
  expect(categoryName('apple_pay_or_google_pay')).toBe('Apple Pay or Google Pay');
  expect(categoryName('change_pin')).toBe('Change PIN');
});

test('confidence next to the cut-off never contradicts the decision', () => {
  expect(againstCutoff(0.46, 0.6022)).toEqual(['46%', '60%']);
  expect(againstCutoff(0.6019, 0.6022)).toEqual(['60.1%', '60.3%']);
  expect(againstCutoff(0.6024, 0.6022)).toEqual(['60.3%', '60.2%']);
});

test('percentages never claim certainty', () => {
  expect(percent(0.9999)).toBe('over 99%');
  expect(percent(0.001)).toBe('under 1%');
  expect(percent(0.576)).toBe('58%');
});
