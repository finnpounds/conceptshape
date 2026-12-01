// The Plato's Key "key swap": precomputed offline on 1.5B-parameter models by
// backend/scripts/build_key_swap.py (too large for the free CPU backend), and
// replayed here from static JSON.

/** [token text, probability] */
export type TokenProb = [string, number];

export interface KeySwapDemo {
  relation: string;
  template: string; // "The capital of {} is the city of"
  subjects: string[];
  answers: Record<string, string>; // recipient's own greedy answer per subject
  donorAnswers: Record<string, string>;
  baseline: Record<string, TokenProb[]>; // unswapped prompt, top 5
  // "<target>|<source>" -> top 5 next tokens under each condition
  cells: Record<string, { self: TokenProb[]; transfer: TokenProb[]; random: TokenProb[] }>;
}

export interface KeySwapData {
  donor: string;
  recipient: string;
  donorLabel: string;
  recipientLabel: string;
  nLayersA: number;
  nLayersB: number;
  dA: number;
  dB: number;
  nFit: number;
  nTestFacts: number;
  nPairs: number;
  nKnown: number;
  depth: { fraction: number; layerA: number; layerB: number; self: number; transfer: number; random: number }[];
  dims: { k: number; swap: number }[];
  best: { fraction: number; layerA: number; layerB: number; k: number | null };
  byRelation: Record<string, { self: number; transfer: number; random: number }>;
  demos: KeySwapDemo[];
}

let cache: Promise<KeySwapData> | null = null;

export function loadKeySwap(): Promise<KeySwapData> {
  if (!cache) {
    cache = fetch("/gallery/key-swap.json").then((r) => {
      if (!r.ok) throw new Error("Couldn't load the key-swap data");
      return r.json() as Promise<KeySwapData>;
    });
    cache.catch(() => { cache = null; }); // allow a retry after a failure
  }
  return cache;
}

/** "Berlin, which is" -> "Berlin" */
export function answerWord(answer: string): string {
  return answer.split(/[,.\n;:]/)[0].trim();
}

const fold = (s: string) =>
  s.normalize("NFKD").replace(/[̀-ͯ]/g, "").trim().toLowerCase();

/** Does this next token start the given answer? (" Ber" starts "Berlin") */
export function tokenStarts(token: string, answer: string): boolean {
  const t = fold(token);
  return t.length > 0 && fold(answerWord(answer)).startsWith(t);
}
