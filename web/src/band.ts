import { h } from './dom';
import { categoryName } from './routing';

/** Real category names, handwritten in the margins of the black band. */
type Name = [label: string, away: number, down: number, turn: number]; // px from the copy, % from the top, degrees

const left: Name[] = [
  ['card_arrival', 60, 8, -6], ['exchange_rate', 4, 15, 4], ['request_refund', 96, 22, -3], ['lost_or_stolen_phone', 10, 30, 5],
  ['pending_top_up', 88, 38, -7], ['card_swallowed', 14, 46, 3], ['transaction_charged_twice', 0, 54, -4], ['passcode_forgotten', 70, 62, 6],
  ['receiving_money', 6, 69, 2], ['verify_my_identity', 84, 77, -5], ['contactless_not_working', 8, 85, 4],
];
const right: Name[] = [
  ['change_pin', 64, 7, 5], ['card_payment_not_recognised', 0, 14, -4], ['cancel_transfer', 90, 23, 6], ['card_not_working', 8, 30, -6],
  ['declined_cash_withdrawal', 40, 38, 3], ['age_limit', 10, 46, -5], ['fiat_currency_support', 56, 53, 4], ['topping_up_by_card', 2, 61, -3],
  ['compromised_card', 84, 68, -7], ['beneficiary_not_allowed', 12, 76, 5], ['get_physical_card', 66, 84, -4],
];
const few = ['card_arrival', 'change_pin', 'pending_top_up', 'age_limit', 'exchange_rate', 'card_swallowed'];
export const written = [...left, ...right].map(([label]) => label);

const COPY = 440; // half the width kept clear for the copy, in px

/** Decoration only, so it is hidden from screen readers. */
export function addHandwriting(band: Element) {
  const side = (names: Name[], edge: 'left' | 'right') =>
    names.map(([label, away, down, turn]) =>
      h('span', { 'data-label': label, style: `${edge}:calc(50% + ${COPY + away}px);top:${down}%;rotate:${turn}deg` }, categoryName(label)),
    );
  band.prepend(h('div', { class: 'handwriting', 'aria-hidden': true }, ...side(left, 'right'), ...side(right, 'left')));
  band.querySelector('.copy')!.append(
    h('div', { class: 'handwriting few', 'aria-hidden': true }, ...few.map((label) => h('span', { 'data-label': label }, categoryName(label)))),
  );
}

/** Lights up the category the open ticket went to, if it is one of the names shown. */
export function lightUp(label: string | undefined) {
  for (const name of document.querySelectorAll<HTMLElement>('.handwriting span')) name.classList.toggle('lit', name.dataset.label === label);
}
