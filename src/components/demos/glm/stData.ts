/**
 * Single-trial designs from the ERP CORE P3 trials at Pz (rare and frequent letters, with each
 * trial's response time). Shared by the single-trial-models demos and their tests.
 *
 * Trials kept: not flagged for artifacts by the authors, and with a response inside the epoch.
 * Predictors: condition coded +0.5 (rare) / −0.5 (frequent), so its coefficient is the rare − frequent
 * difference; response time centred within each participant and condition and expressed per
 * 100 ms, so its coefficient is the change in µV for a trial 100 ms slower than that participant's
 * typical trial in that condition.
 */
import type { ErpcoreTrials } from '../../../lib/data/erpcore';
import { meanInWindow } from '../../../lib/data/erpcore';
import type { LmmGroup } from '../../../lib/dsp/mixedModel';

export type StModel = 'cond' | 'cond+rt' | 'cond*rt';

export const MODEL_TERMS: Record<StModel, string[]> = {
  cond: ['Intercept', 'Rare − frequent'],
  'cond+rt': ['Intercept', 'Rare − frequent', 'RT (per 100 ms)'],
  'cond*rt': ['Intercept', 'Rare − frequent', 'RT (per 100 ms)', 'Condition × RT'],
};

export interface StSubject {
  subject: number;
  /** Single trials (µV over time), rare trials first. */
  trials: Float64Array[];
  cond: number[];
  /** Centred RT, per 100 ms. */
  rtc: number[];
  rt: number[];
}

type TrialsSubject = ErpcoreTrials['subjects'][number];

function keptIndices(s: TrialsSubject, name: 'rare' | 'frequent'): number[] {
  const idx: number[] = [];
  s.trials[name].forEach((_, i) => {
    const r = s.rt[name][i];
    if (!s.flagged[name][i] && r !== null && Number.isFinite(r)) idx.push(i);
  });
  return idx;
}

function build(s: TrialsSubject, idxBy: Record<'rare' | 'frequent', number[]>): StSubject {
  const out: StSubject = { subject: s.subject, trials: [], cond: [], rtc: [], rt: [] };
  for (const [name, code] of [
    ['rare', 0.5],
    ['frequent', -0.5],
  ] as const) {
    const idx = idxBy[name];
    const rts = idx.map((i) => s.rt[name][i] as number);
    const m = rts.reduce((x, y) => x + y, 0) / rts.length;
    idx.forEach((i, k) => {
      out.trials.push(s.trials[name][i]);
      out.cond.push(code);
      out.rt.push(rts[k]);
      out.rtc.push((rts[k] - m) / 100);
    });
  }
  return out;
}

/** Seeded subset of `k` indices (partial Fisher-Yates), returned in recording order, and the rest. */
function subset(idx: number[], k: number, rand: () => number): [number[], number[]] {
  if (idx.length <= k) return [idx, []];
  const a = idx.slice();
  for (let i = 0; i < k; i++) {
    const j = i + Math.floor(rand() * (a.length - i));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return [a.slice(0, k).sort((x, y) => x - y), a.slice(k).sort((x, y) => x - y)];
}

/** Kept trials of each participant; `perCondition` keeps a random subset of that size (seeded). */
export function stSubjects(data: ErpcoreTrials, opts: { perCondition?: number; rand?: () => number } = {}): StSubject[] {
  return stSplit(data, opts).map((x) => x.sample);
}

/**
 * As stSubjects, also returning each participant's trials left out of the subset (RT re-centred
 * within them), for checking estimates against independent data. `rest` is null without a subset
 * or when a condition has no trial left out.
 */
export function stSplit(data: ErpcoreTrials, opts: { perCondition?: number; rand?: () => number } = {}): { sample: StSubject; rest: StSubject | null }[] {
  return data.subjects.map((s) => {
    const r = keptIndices(s, 'rare');
    const f = keptIndices(s, 'frequent');
    if (!opts.perCondition || !opts.rand) return { sample: build(s, { rare: r, frequent: f }), rest: null };
    const [rs, rr] = subset(r, opts.perCondition, opts.rand);
    const [fs, fr] = subset(f, opts.perCondition, opts.rand);
    return { sample: build(s, { rare: rs, frequent: fs }), rest: rr.length >= 2 && fr.length >= 2 ? build(s, { rare: rr, frequent: fr }) : null };
  });
}

/** Design matrix (row-major n × p) of one participant for a model. */
export function stDesign(s: StSubject, model: StModel): { X: Float64Array; p: number } {
  const p = MODEL_TERMS[model].length;
  const n = s.cond.length;
  const X = new Float64Array(n * p);
  for (let i = 0; i < n; i++) {
    X[i * p] = 1;
    X[i * p + 1] = s.cond[i];
    if (p > 2) X[i * p + 2] = s.rtc[i];
    if (p > 3) X[i * p + 3] = s.cond[i] * s.rtc[i];
  }
  return { X, p };
}

/** Mixed-model groups for a window amplitude: fixed effects of the model, random intercept + one slope. */
export function stLmmGroups(subs: StSubject[], times: Float64Array, windowMs: [number, number], model: StModel, randomSlope: 'cond' | 'rt'): LmmGroup[] {
  return subs.map((s) => {
    const { X } = stDesign(s, model);
    const n = s.cond.length;
    const Z = new Float64Array(n * 2);
    for (let i = 0; i < n; i++) {
      Z[i * 2] = 1;
      Z[i * 2 + 1] = randomSlope === 'cond' ? s.cond[i] : s.rtc[i];
    }
    return { X, Z, y: s.trials.map((x) => meanInWindow(x, times, windowMs)) };
  });
}
