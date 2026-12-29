/** GPT-2 byte-pair encoding. It must match the Python tokenizer exactly, or the
 *  model receives different input than it was trained on. test/tokenizer.test.ts
 *  checks it against outputs recorded from the reference library. */

// Same split rule as GPT-2: contractions, words, numbers, symbols, whitespace.
const PIECES = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

/** GPT-2 writes every byte as a printable character, so merges can be plain text. */
function byteAlphabet(): string[] {
  const printable = (b: number) =>
    (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
  let next = 256;
  return Array.from({ length: 256 }, (_, b) =>
    String.fromCharCode(printable(b) ? b : next++),
  );
}

export class Tokenizer {
  private readonly bytes = byteAlphabet();
  private readonly ranks = new Map<string, number>();
  private readonly vocab: Map<string, number>;
  private readonly cache = new Map<string, number[]>();

  constructor(vocab: Record<string, number>, merges: string) {
    this.vocab = new Map(Object.entries(vocab));
    for (const line of merges.split('\n')) {
      const pair = line.trimEnd();
      if (pair && !pair.startsWith('#version')) this.ranks.set(pair, this.ranks.size);
    }
  }

  encode(text: string): number[] {
    const ids: number[] = [];
    const utf8 = new TextEncoder();
    for (const [piece] of text.matchAll(PIECES)) {
      let word = '';
      for (const byte of utf8.encode(piece)) word += this.bytes[byte];
      ids.push(...this.merge(word));
    }
    return ids;
  }

  /** Repeatedly join the neighbouring pair that GPT-2 learned earliest. */
  private merge(word: string): number[] {
    const known = this.cache.get(word);
    if (known) return known;
    let parts = [...word];
    while (parts.length > 1) {
      let best = Infinity;
      let pair = '';
      for (let i = 0; i < parts.length - 1; i++) {
        const candidate = `${parts[i]} ${parts[i + 1]}`;
        const rank = this.ranks.get(candidate) ?? Infinity;
        if (rank < best) [best, pair] = [rank, candidate];
      }
      if (best === Infinity) break;
      const joined: string[] = [];
      for (let i = 0; i < parts.length; i++) {
        if (i < parts.length - 1 && `${parts[i]} ${parts[i + 1]}` === pair) {
          joined.push(parts[i] + parts[++i]);
        } else joined.push(parts[i]);
      }
      parts = joined;
    }
    const ids = parts.map((part) => {
      const id = this.vocab.get(part);
      if (id === undefined) throw new Error(`Unknown token: ${part}`);
      return id;
    });
    if (this.cache.size < 5000) this.cache.set(word, ids);
    return ids;
  }
}

/** The training messages are single lines, and a line break costs the model some accuracy. */
export const joinLines = (text: string): string => text.trim().replace(/\s*[\r\n]+\s*/g, ' ');
