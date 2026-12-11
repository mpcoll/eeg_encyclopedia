/**
 * Real N170 single trials with items (mixed-models page): decoding of public/data/mm_n170_items.json
 * and the designs of the three models compared on the page.
 */
import type { CrossedLmmData, RandomTerm } from '../../../lib/dsp/crossedLmm';

export interface N170Items {
  n: number;
  nS: number;
  nI: number;
  s: Int32Array;
  item: Int32Array;
  amp: Float64Array;
  /** Condition coded ±0.5 (cars +0.5, faces −0.5). */
  c: Float64Array;
  subjects: string[];
}

export interface N170ItemsJson {
  subjects: string[];
  rows: number[][];
}

export function n170ItemData(meta: N170ItemsJson): N170Items {
  const n = meta.rows.length;
  const s = new Int32Array(n);
  const item = new Int32Array(n);
  const amp = new Float64Array(n);
  const c = new Float64Array(n);
  let nS = 0;
  let nI = 0;
  meta.rows.forEach((r, i) => {
    s[i] = r[0];
    item[i] = r[1];
    amp[i] = r[2];
    c[i] = r[1] >= 40 ? 0.5 : -0.5;
    nS = Math.max(nS, r[0] + 1);
    nI = Math.max(nI, r[1] + 1);
  });
  return { n, nS, nI, s, item, amp, c, subjects: meta.subjects };
}

export type MmModel = 'intercept' | 'slope' | 'crossed';

export const MM_MODEL_LABEL: Record<MmModel, string> = {
  intercept: '(1 | participant)',
  slope: '(1 + cond || participant)',
  crossed: '(1 + cond || participant) + (1 | image)',
};

/** Design of amp ~ cond with the random terms of the chosen model. */
export function n170Design(d: N170Items, model: MmModel, withFixedCond = true): CrossedLmmData {
  const p = withFixedCond ? 2 : 1;
  const X = new Float64Array(d.n * p);
  for (let i = 0; i < d.n; i++) {
    X[i * p] = 1;
    if (withFixedCond) X[i * p + 1] = d.c[i];
  }
  const terms: RandomTerm[] = [{ name: 'participant', group: d.s, nLevels: d.nS }];
  if (model !== 'intercept') terms.push({ name: 'participant × cond', group: d.s, nLevels: d.nS, covariate: d.c });
  if (model === 'crossed') terms.push({ name: 'image', group: d.item, nLevels: d.nI });
  return { y: d.amp, X, p, terms };
}
