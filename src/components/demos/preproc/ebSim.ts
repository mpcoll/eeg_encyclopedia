/**
 * Simulated epochs for the baseline demos of preprocessing/epoching-baseline.
 * Two conditions share a P3-like response; condition A can carry a pre-stimulus difference that
 * either persists through the epoch (a slow drift) or ends at stimulus onset (anticipation that
 * resolves). Each trial has a random DC offset and AR(1) background noise.
 */
import { gaussian, rng } from '../../../lib/dsp/random';
import { regressionBaseline, windowMean } from '../../../lib/dsp/epochBaseline';

export const EB_FS = 250;
export const EB_TMIN = -0.6;
export const EB_TMAX = 0.8;
export const EB_N_TRIALS = 100; // per condition
export const EB_WINDOW: [number, number] = [0.3, 0.5];
export const EB_OFFSET_SD = 5; // µV, per-trial DC offset
export const EB_NOISE_SD = 4; // µV, stationary SD of the AR(1) noise
export const EB_AR = 0.95;

export type PreKind = 'persists' | 'ends';

export function ebTimes(): Float64Array {
  const n = Math.round((EB_TMAX - EB_TMIN) * EB_FS) + 1;
  return Float64Array.from({ length: n }, (_, k) => EB_TMIN + k / EB_FS);
}

/** P3-like response shared by both conditions (µV). */
export const p3 = (t: number) => 6 * Math.exp(-((t - 0.35) ** 2) / (2 * 0.08 ** 2));

/** Extra activity of condition A that is not caused by the stimulus (µV). */
export function preStim(kind: PreKind, amp: number, t: number): number {
  if (kind === 'persists') return amp; // the same shift over the whole epoch
  // a ramp from -500 ms to the stimulus, then back to zero by 150 ms
  if (t < -0.5) return 0;
  if (t <= 0) return (amp * (t + 0.5)) / 0.5;
  if (t <= 0.15) return amp * (1 - t / 0.15);
  return 0;
}

export interface EBSimResult {
  times: Float64Array;
  /** trials[cond][trial] */
  trials: Float64Array[][];
  /** Window means and baseline means per trial: y[cond][trial], base[cond][trial] */
  y: number[][];
  base: number[][];
}

export function simulateEpochs(kind: PreKind, amp: number, effect: number, base: [number, number], seed: number): EBSimResult {
  const times = ebTimes();
  const g = gaussian(rng(seed));
  const innov = EB_NOISE_SD * Math.sqrt(1 - EB_AR * EB_AR);
  const trials: Float64Array[][] = [[], []];
  for (let c = 0; c < 2; c++) {
    for (let k = 0; k < EB_N_TRIALS; k++) {
      const x = new Float64Array(times.length);
      const off = EB_OFFSET_SD * g();
      let e = EB_NOISE_SD * g();
      for (let i = 0; i < times.length; i++) {
        const t = times[i];
        if (i > 0) e = EB_AR * e + innov * g();
        const signal = p3(t) * (c === 0 ? 1 + effect / 6 : 1) + (c === 0 ? preStim(kind, amp, t) : 0);
        x[i] = signal + off + e;
      }
      trials[c].push(x);
    }
  }
  const y = trials.map((tr) => tr.map((x) => windowMean(x, times, EB_WINDOW[0], EB_WINDOW[1])));
  const b = trials.map((tr) => tr.map((x) => windowMean(x, times, base[0], base[1])));
  return { times, trials, y, base: b };
}

function meanSe(a: number[], b: number[]) {
  const m = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length;
  const vr = (v: number[]) => {
    const mu = m(v);
    return v.reduce((s, x) => s + (x - mu) ** 2, 0) / (v.length - 1);
  };
  return { diff: m(a) - m(b), se: Math.sqrt(vr(a) / a.length + vr(b) / b.length), sdA: Math.sqrt(vr(a)), sdB: Math.sqrt(vr(b)) };
}

/** A - B in the measurement window with no correction, subtraction and regression. */
export function baselineEstimates(r: EBSimResult) {
  const none = meanSe(r.y[0], r.y[1]);
  const sub = meanSe(
    r.y[0].map((v, i) => v - r.base[0][i]),
    r.y[1].map((v, i) => v - r.base[1][i]),
  );
  const yAll = [...r.y[0], ...r.y[1]];
  const cond = [...r.y[0].map(() => 1), ...r.y[1].map(() => 0)];
  const bAll = [...r.base[0], ...r.base[1]];
  const reg = regressionBaseline(yAll, cond, bAll);
  const sdTrial = (vals: number[][]) => Math.sqrt((meanSe(vals[0], vals[1]).sdA ** 2 + meanSe(vals[0], vals[1]).sdB ** 2) / 2);
  return {
    none,
    sub,
    reg,
    sdNone: sdTrial(r.y),
    sdSub: sdTrial(r.y.map((c, j) => c.map((v, i) => v - r.base[j][i]))),
  };
}
