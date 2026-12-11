/**
 * RSA on the ERP CORE N170 category averages (four categories, two folds per participant):
 * time-resolved RDMs with four distance measures, model comparisons and the noise ceiling.
 * Pure functions, used by RSABuild and RSAModels and tested in src/lib/dsp/__tests__/rsa.test.ts.
 */
import type { RsaN170 } from '../../../lib/data/rsaN170';
import { compareRdms, correlationRdm, crossValidatedRdm, euclideanRdm, noiseCeiling, whiten, whitener, type Distance, type RdmCompare } from '../../../lib/dsp/rsa';

export const CATS = ['faces', 'cars', 'scrambled faces', 'scrambled cars'];
export const CAT_SHORT = ['F', 'C', 'SF', 'SC'];
/** Pairs in condensed order: (F,C) (F,SF) (F,SC) (C,SF) (C,SC) (SF,SC) */
export const PAIRS: [number, number][] = [
  [0, 1],
  [0, 2],
  [0, 3],
  [1, 2],
  [1, 3],
  [2, 3],
];

export const MODELS: { key: string; label: string; rdm: number[] }[] = [
  { key: 'face', label: 'Face vs rest', rdm: [1, 1, 1, 0, 0, 0] },
  { key: 'intact', label: 'Intact vs scrambled', rdm: [0, 1, 1, 1, 1, 0] },
  { key: 'shape', label: 'Face-like vs car-like', rdm: [1, 0, 1, 1, 0, 1] },
];

const wCache = new WeakMap<Float64Array, Float64Array>();
function subjectWhitener(cov: Float64Array, n: number): Float64Array {
  let W = wCache.get(cov);
  if (!W) {
    W = whitener(cov, n);
    wCache.set(cov, W);
  }
  return W;
}

/** RDMs of every participant at every time point: [subject][time] = Float64Array(6). */
export function allRdms(d: RsaN170, distance: Distance): Float64Array[][] {
  const C = d.nChan;
  return d.subjects.map((s) => {
    const W = distance === 'mahalanobis' || distance === 'crossnobis' ? subjectWhitener(s.cov, C) : null;
    return d.times.map((_, t) => {
      const f1 = s.folds[0].map((cat) => cat[t]);
      const f2 = s.folds[1].map((cat) => cat[t]);
      if (distance === 'crossnobis') return crossValidatedRdm([whiten(f1, W!, C), whiten(f2, W!, C)]);
      const mean = f1.map((p, k) => Float64Array.from(p, (v, c) => (v + f2[k][c]) / 2));
      if (distance === 'correlation') return correlationRdm(mean);
      if (distance === 'euclidean') return euclideanRdm(mean);
      return euclideanRdm(whiten(mean, W!, C));
    });
  });
}

/** Mean and standard error over participants of each pair at each time: [time][pair]. */
export function groupMean(rdms: Float64Array[][]): { mean: Float64Array[]; sem: Float64Array[] } {
  const S = rdms.length;
  const T = rdms[0].length;
  const P = rdms[0][0].length;
  const mean: Float64Array[] = [];
  const sem: Float64Array[] = [];
  for (let t = 0; t < T; t++) {
    const m = new Float64Array(P);
    const e = new Float64Array(P);
    for (let p = 0; p < P; p++) {
      let s1 = 0;
      for (let s = 0; s < S; s++) s1 += rdms[s][t][p];
      const mu = s1 / S;
      let ss = 0;
      for (let s = 0; s < S; s++) ss += (rdms[s][t][p] - mu) ** 2;
      m[p] = mu;
      e[p] = Math.sqrt(ss / (S - 1) / S);
    }
    mean.push(m);
    sem.push(e);
  }
  return { mean, sem };
}

/** Per participant and time point, the correlation of their RDM with each model: [model][time][subject]. */
export function modelFits(rdms: Float64Array[][], method: RdmCompare): Float64Array[][] {
  const T = rdms[0].length;
  return MODELS.map((m) => Array.from({ length: T }, (_, t) => Float64Array.from(rdms, (r) => compareRdms(m.rdm, r[t], method))));
}

/** Noise ceiling at each time point. */
export function ceilings(rdms: Float64Array[][], method: RdmCompare): { lower: number; upper: number }[] {
  const T = rdms[0].length;
  return Array.from({ length: T }, (_, t) => {
    const v = rdms.map((r) => r[t]);
    // A participant whose RDM is constant (all ties) has no defined rank correlation; skip such RDMs.
    const ok = v.filter((x) => x.some((y) => y !== x[0]));
    return noiseCeiling(ok, method);
  });
}

/** Mean over the time points inside [t0, t1] (s). */
export function windowMean(times: number[], y: ArrayLike<number>, t0: number, t1: number): number {
  let s = 0;
  let n = 0;
  times.forEach((t, i) => {
    if (t >= t0 - 1e-9 && t <= t1 + 1e-9) {
      s += y[i];
      n++;
    }
  });
  return s / n;
}
