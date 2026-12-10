/**
 * Regression ERPs on the ERP CORE P3 single trials (Pz, 128 Hz): design matrices for one
 * participant, first-level fits and the second level across participants. Pure functions, used by
 * GLMRerp and tested in src/lib/dsp/__tests__/glmDemos.test.ts.
 */
import type { ErpcoreSubjectTrials, ErpcoreTrials } from '../../../lib/data/erpcore';
import { centered, factorColumns, interaction, ols, row, secondLevel, toMatrix, type Coding, type DesignColumn, type OlsResult } from '../../../lib/dsp/glm';

export type Model = 'cond' | 'cond+rt' | 'cond*rt';

/** RT unit for the slope: µV per 100 ms. */
export const RT_UNIT_MS = 100;

export interface SubjectDesign {
  subject: number;
  cols: DesignColumn[];
  X: Float64Array;
  n: number;
  p: number;
  names: string[];
  /** n × T, row-major (trials × time points). */
  Y: Float64Array;
  T: number;
  cond: ('rare' | 'frequent')[];
  rt: number[];
}

/** Non-flagged trials with a response inside the epoch, rare then frequent. */
export function usableTrials(s: ErpcoreSubjectTrials): { y: Float64Array[]; cond: ('rare' | 'frequent')[]; rt: number[] } {
  const y: Float64Array[] = [];
  const cond: ('rare' | 'frequent')[] = [];
  const rt: number[] = [];
  for (const c of ['rare', 'frequent'] as const) {
    s.trials[c].forEach((tr, i) => {
      const r = s.rt[c][i];
      if (s.flagged[c][i] || r === null) return;
      y.push(tr);
      cond.push(c);
      rt.push(r);
    });
  }
  return { y, cond, rt };
}

/** Columns of the chosen model. Level order: dummy and effect code rare first (effect: rare = +1,
 * frequent = −1); treatment uses frequent as the reference (beta = rare − frequent). */
export function modelColumns(cond: string[], rt: number[], model: Model, coding: Coding): DesignColumn[] {
  const order = coding === 'treatment' ? ['frequent', 'rare'] : ['rare', 'frequent'];
  const f = factorColumns(cond, order, coding);
  if (model === 'cond') return f;
  const r = centered(`RT (per ${RT_UNIT_MS} ms)`, rt, RT_UNIT_MS);
  if (model === 'cond+rt') return [...f, r];
  if (coding === 'dummy') return [...f, ...f.map((c) => ({ ...interaction(c, r), name: `${c.name} × RT` }))];
  const nonIntercept = f.filter((c) => c.name !== 'intercept');
  return [...f, r, ...nonIntercept.map((c) => interaction(c, r))];
}

export function subjectDesign(s: ErpcoreSubjectTrials, model: Model, coding: Coding): SubjectDesign {
  const { y, cond, rt } = usableTrials(s);
  const cols = modelColumns(cond, rt, model, coding);
  const { X, n, p, names } = toMatrix(cols);
  const T = y[0].length;
  const Y = new Float64Array(n * T);
  y.forEach((tr, i) => Y.set(tr, i * T));
  return { subject: s.subject, cols, X, n, p, names, Y, T, cond, rt };
}

export function fitSubject(d: SubjectDesign): OlsResult {
  return ols(d.X, d.n, d.p, d.Y, d.T, d.names);
}

/** Per-condition average of the same trials as the design (for the regression = averaging check). */
export function conditionAverages(d: SubjectDesign): Record<'rare' | 'frequent', Float64Array> {
  const out = { rare: new Float64Array(d.T), frequent: new Float64Array(d.T) };
  const cnt = { rare: 0, frequent: 0 };
  d.cond.forEach((c, i) => {
    cnt[c]++;
    for (let k = 0; k < d.T; k++) out[c][k] += d.Y[i * d.T + k];
  });
  for (const c of ['rare', 'frequent'] as const) for (let k = 0; k < d.T; k++) out[c][k] /= cnt[c];
  return out;
}

export interface GroupFit {
  names: string[];
  /** betas[predictor][subject] */
  betas: Float64Array[][];
  second: ReturnType<typeof secondLevel>[];
  fits: OlsResult[];
  designs: SubjectDesign[];
}

export function groupFit(data: ErpcoreTrials, model: Model, coding: Coding): GroupFit {
  const designs = data.subjects.map((s) => subjectDesign(s, model, coding));
  const fits = designs.map(fitSubject);
  const names = designs[0].names;
  const betas = names.map((_, j) => fits.map((f) => row(f.beta, j, f.m)));
  return { names, betas, second: betas.map((b) => secondLevel(b)), fits, designs };
}

/**
 * Model check for rare trials: split each participant's rare trials into RT terciles, and compare
 * the observed tercile average with the model's prediction (mean of X_i·B over the same trials),
 * averaged across participants.
 */
export function terciles(g: GroupFit): { observed: Float64Array[]; predicted: Float64Array[]; meanRt: number[] } {
  const T = g.designs[0].T;
  const obs = [0, 1, 2].map(() => new Float64Array(T));
  const pred = [0, 1, 2].map(() => new Float64Array(T));
  const rts = [0, 0, 0];
  g.designs.forEach((d, si) => {
    const f = g.fits[si];
    const idx = d.cond.map((c, i) => (c === 'rare' ? i : -1)).filter((i) => i >= 0);
    idx.sort((a, b) => d.rt[a] - d.rt[b] || a - b);
    const bins = [0, 1, 2].map((b) => idx.slice(Math.floor((b * idx.length) / 3), Math.floor(((b + 1) * idx.length) / 3)));
    bins.forEach((bin, b) => {
      for (const i of bin) {
        rts[b] += d.rt[i] / bin.length / g.designs.length;
        for (let k = 0; k < T; k++) {
          obs[b][k] += d.Y[i * T + k] / bin.length / g.designs.length;
          let yh = 0;
          for (let j = 0; j < d.p; j++) yh += d.X[i * d.p + j] * f.beta[j * T + k];
          pred[b][k] += yh / bin.length / g.designs.length;
        }
      }
    });
  });
  return { observed: obs, predicted: pred, meanRt: rts };
}
