/**
 * Analyses for the classic-result demo of preprocessing/ica: averaging all trials, rejecting
 * blink trials, regressing the EOG channel out of the EEG, and ICA. Channel 0 of every trial is VEOG,
 * channels 1–5 are EEG (Fp1, Fz, Cz, Pz, Oz).
 */
import { correlation, fastica, kurtosis, removeComponents, type Mat } from '../../../lib/dsp/ica';

export type Trials = Float64Array[][];

/** Average of the selected trials, channels × time (null if no trial is left). */
export function average(data: Trials, idx: number[]): Float64Array[] | null {
  if (!idx.length) return null;
  const nc = data[0].length;
  const nt = data[0][0].length;
  const out = Array.from({ length: nc }, () => new Float64Array(nt));
  for (const k of idx) for (let c = 0; c < nc; c++) for (let t = 0; t < nt; t++) out[c][t] += data[k][c][t] / idx.length;
  return out;
}

/** Subtract each channel's mean over the pre-stimulus interval (t < 0), in place. */
export function baselineCorrect(avg: Float64Array[] | null, times: number[]): Float64Array[] | null {
  if (!avg) return null;
  for (const row of avg) {
    let s = 0;
    let n = 0;
    for (let i = 0; i < times.length; i++)
      if (times[i] < 0) {
        s += row[i];
        n++;
      }
    const m = s / n;
    for (let i = 0; i < row.length; i++) row[i] -= m;
  }
  return avg;
}

/** Trials whose VEOG peak-to-peak amplitude stays below the threshold (µV). */
export function keptByRejection(data: Trials, thresholdUv: number): number[] {
  const keep: number[] = [];
  data.forEach((trial, k) => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of trial[0]) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    if (hi - lo < thresholdUv) keep.push(k);
  });
  return keep;
}

/**
 * Regression: for each EEG channel, b = cov(EEG, VEOG) / var(VEOG) over all samples of all trials,
 * then EEG − b · VEOG. Returns the corrected trials and the coefficients.
 */
export function regressEog(data: Trials): { data: Trials; b: number[] } {
  const nc = data[0].length;
  const all = (c: number) => data.flatMap((tr) => Array.from(tr[c]));
  const eog = all(0);
  const me = eog.reduce((s, v) => s + v, 0) / eog.length;
  const ve = eog.reduce((s, v) => s + (v - me) ** 2, 0);
  const b = [0];
  for (let c = 1; c < nc; c++) {
    const x = all(c);
    const mx = x.reduce((s, v) => s + v, 0) / x.length;
    let cv = 0;
    for (let i = 0; i < x.length; i++) cv += (x[i] - mx) * (eog[i] - me);
    b.push(cv / ve);
  }
  const out = data.map((tr) => tr.map((row, c) => (c === 0 ? Float64Array.from(row) : row.map((v, t) => v - b[c] * tr[0][t]))));
  return { data: out, b };
}

export interface IcaFit {
  mixing: Mat;
  sources: Mat;
  /** EEG channels (rows) concatenated over trials. */
  X: Mat;
  /** |correlation| of each component with VEOG. */
  rEog: number[];
  kurt: number[];
  nTrials: number;
  nt: number;
}

/** ICA (FastICA) on the five EEG channels, all trials concatenated. */
export function fitIca(data: Trials, seed = 1): IcaFit {
  const nt = data[0][0].length;
  const X: Mat = [1, 2, 3, 4, 5].map((c) => {
    const row = new Float64Array(data.length * nt);
    data.forEach((tr, k) => row.set(tr[c], k * nt));
    return row;
  });
  const eog = new Float64Array(data.length * nt);
  data.forEach((tr, k) => eog.set(tr[0], k * nt));
  const res = fastica(X, { seed, maxIter: 1000, tol: 1e-7 });
  return {
    mixing: res.mixing,
    sources: res.sources,
    X,
    rEog: res.sources.map((s) => Math.abs(correlation(s, eog))),
    kurt: res.sources.map((s) => kurtosis(s)),
    nTrials: data.length,
    nt,
  };
}

/** Remove components and cut the cleaned EEG back into trials (VEOG copied unchanged). */
export function icaClean(data: Trials, fit: IcaFit, drop: number[]): Trials {
  const clean = removeComponents(fit.X, fit.mixing, fit.sources, drop);
  return data.map((tr, k) => [Float64Array.from(tr[0]), ...clean.map((row) => row.slice(k * fit.nt, (k + 1) * fit.nt))]);
}

export function meanIn(x: ArrayLike<number>, times: number[], t0: number, t1: number): number {
  let s = 0;
  let n = 0;
  for (let i = 0; i < times.length; i++)
    if (times[i] >= t0 - 1e-9 && times[i] <= t1 + 1e-9) {
      s += x[i];
      n++;
    }
  return s / n;
}
