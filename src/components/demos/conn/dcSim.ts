/**
 * Simulations for the directed-connectivity demos: networks of damped oscillators (VAR(2) nodes)
 * with lagged couplings, observed directly or through mixing and sensor noise.
 * Random numbers: mulberry32 + Box–Muller (src/lib/dsp/random.ts), in the order documented below,
 * so the Python code panels reproduce the browser's data exactly.
 */
import { gaussian, rng } from '../../../lib/dsp/random';
import { firFilter, mneFir } from '../../../lib/dsp/filterDesign';
import { fitVar, grangerTime, selectOrder, simulateVar, timeReverse, type VarModel } from '../../../lib/dsp/directed';

export const DC_SFREQ = 200;
/** Every node: x(t) = 2r cos(2πf/fs) x(t−1) − r² x(t−2) + input + noise. */
export const DC_F0 = 10;
export const DC_R = 0.9;
/** Couplings act at a lag of 2 samples (10 ms). */
export const DC_LAG = 2;
export const DC_MAXP = 15;
/** Highest order tried after band-pass filtering, where BIC asks for far more lags. */
export const DC_MAXP_FILTERED = 40;

/**
 * VAR coefficient matrices for n oscillator nodes and couplings [target, source, weight, lag]
 * (lag in samples, default DC_LAG).
 */
export function oscillatorNetwork(n: number, couplings: [number, number, number, number?][], f0 = DC_F0, r = DC_R, sfreq = DC_SFREQ): Float64Array[] {
  const p = Math.max(2, ...couplings.map((c) => c[3] ?? DC_LAG));
  const A = Array.from({ length: p }, () => new Float64Array(n * n));
  for (let i = 0; i < n; i++) {
    A[0][i * n + i] = 2 * r * Math.cos((2 * Math.PI * f0) / sfreq);
    A[1][i * n + i] = -r * r;
  }
  for (const [t, s, w, lag] of couplings) A[(lag ?? DC_LAG) - 1][t * n + s] += w;
  return A;
}

/** The true model as a VarModel (unit noise), for the true PDC/DTF curves. */
export function trueModel(A: Float64Array[], n: number): VarModel {
  const sigma = new Float64Array(n * n);
  for (let i = 0; i < n; i++) sigma[i * n + i] = 1;
  return { n, p: A.length, A, sigma, nObs: Infinity };
}

/* ------------------------------------------------------------------ 3-node network */

export interface NetworkCouplings {
  xy: number;
  yz: number;
  xz: number;
}

/** Nodes X, Y, Z (0, 1, 2); unit noise; draws n·3 normals, time-major (see simulateVar). */
export function simulateNetwork(c: NetworkCouplings, duration: number, seed: number) {
  const A = oscillatorNetwork(3, [
    [1, 0, c.xy],
    [2, 1, c.yz],
    [2, 0, c.xz],
  ]);
  const g = gaussian(rng(seed));
  const data = simulateVar(A, [1, 1, 1], Math.round(duration * DC_SFREQ), g);
  return { A, data };
}

/** χ² quantile (Wilson–Hilferty), for the asymptotic chance level of N·GC ~ χ²_df. */
export function chi2Quantile(df: number, z = 1.6449): number {
  const a = 2 / (9 * df);
  return df * Math.pow(1 - a + z * Math.sqrt(a), 3);
}

/** 95% chance level of time-domain GC with p lags and one source channel, N observations. */
export function gcChance(p: number, nObs: number): number {
  return chi2Quantile(p) / nObs;
}

export interface NetworkAnalysis {
  p: number;
  pairwise: Float64Array;
  conditional: Float64Array;
  model: VarModel;
  chance: number;
}

export function analyzeNetwork(data: Float64Array[], fixedP: number | null): NetworkAnalysis {
  const ep = [data];
  const p = fixedP ?? Math.max(1, selectOrder(ep, DC_MAXP, { minP: 1 }).pBic);
  const n = data.length;
  const pairwise = new Float64Array(n * n);
  const conditional = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++)
      if (i !== j) {
        pairwise[i * n + j] = grangerTime(ep, p, i, j, { conditional: false });
        conditional[i * n + j] = grangerTime(ep, p, i, j, { conditional: true });
      }
  const model = fitVar(ep, p);
  return { p, pairwise, conditional, model, chance: gcChance(p, data[0].length - p) };
}

/* ------------------------------------------------------------------ two sensors, pitfalls */

export type DCScenario = 'true' | 'none' | 'single' | 'common';

export interface PitfallParams {
  scenario: DCScenario;
  /** Fraction of each source in the other sensor. */
  mix: number;
  /** SD of white sensor noise, relative to the SD of the sources. */
  noiseA: number;
  noiseB: number;
  duration: number;
  seed: number;
}

export const DC_COUPLING = 0.4;

/**
 * Sources X, Y and a third region Z, simulated together (time-major draws, 3 per sample):
 *   true:   X → Y (0.4, lag 2 samples)
 *   none:   independent
 *   single: Y is not used; both sensors see X
 *   common: Z → X (0.4, lag 2) and Z → Y (0.4, lag 6): Z is not recorded
 * Then 2 white-noise sequences (sensor A, then sensor B), n each. Sources are scaled to unit SD.
 * Sensor A = X + mix·Y + noiseA·nA, sensor B = Y + mix·X + noiseB·nB (single: both see X).
 */
export function simulatePitfall(p: PitfallParams) {
  const couplings: [number, number, number, number?][] =
    p.scenario === 'true'
      ? [[1, 0, DC_COUPLING]]
      : p.scenario === 'common'
        ? [
            [0, 2, DC_COUPLING, 2],
            [1, 2, DC_COUPLING, 6],
          ]
        : [];
  const A = oscillatorNetwork(3, couplings);
  const g = gaussian(rng(p.seed));
  const n = Math.round(p.duration * DC_SFREQ);
  const src = simulateVar(A, [1, 1, 1], n, g).map(unitSd);
  const nA = Float64Array.from({ length: n }, () => g());
  const nB = Float64Array.from({ length: n }, () => g());
  const X = src[0];
  const Y = p.scenario === 'single' ? src[0] : src[1];
  const a = new Float64Array(n);
  const b = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    a[t] = X[t] + (p.scenario === 'single' ? 0 : p.mix * Y[t]) + p.noiseA * nA[t];
    b[t] = Y[t] + (p.scenario === 'single' ? 0 : p.mix * X[t]) + p.noiseB * nB[t];
  }
  return { a, b, z: src[2] };
}

export function unitSd(x: Float64Array): Float64Array {
  let m = 0;
  for (const v of x) m += v;
  m /= x.length;
  let s = 0;
  for (const v of x) s += (v - m) ** 2;
  s = Math.sqrt(s / x.length);
  return x.map((v) => (v - m) / s);
}

/** MNE's default FIR band-pass, zero phase. */
export function bandpass(x: Float64Array, l: number, h: number): Float64Array {
  return firFilter(mneFir({ sfreq: DC_SFREQ, lFreq: l, hFreq: h }).h, x, 'zero');
}

export interface PairAnalysis {
  p: number;
  ab: number;
  ba: number;
  abRev: number;
  baRev: number;
  chance: number;
}

/** GC between sensors A (0) and B (1), conditioned on any further channels, and time-reversed. */
export function analyzePair(signals: Float64Array[], maxP = DC_MAXP): PairAnalysis {
  const ep = [signals];
  const p = Math.max(1, selectOrder(ep, maxP, { minP: 1 }).pBic);
  const rev = timeReverse(ep);
  const gc = (e: ArrayLike<ArrayLike<number>>[], t: number, s: number) => grangerTime(e, p, t, s, { conditional: true });
  return {
    p,
    ab: gc(ep, 1, 0),
    ba: gc(ep, 0, 1),
    abRev: gc(rev, 1, 0),
    baRev: gc(rev, 0, 1),
    chance: gcChance(p, signals[0].length - p),
  };
}

/* ------------------------------------------------------------------ beta network (classic) */

export const BETA_F0 = 20;
export const BETA_NAMES = ['S1', 'M1', '7b'];

export interface BetaCouplings {
  s1m1: number;
  s17b: number;
  b7m1: number;
  /** Feedback from M1 to S1. */
  m1s1: number;
}

export const BETA_DEFAULT: BetaCouplings = { s1m1: 0.12, s17b: 0.12, b7m1: 0.08, m1s1: 0 };

/** Three 20 Hz oscillators S1, M1, 7b (0, 1, 2), couplings at 2 samples; unit noise, time-major draws. */
export function simulateBeta(c: BetaCouplings, duration: number, seed: number) {
  const A = oscillatorNetwork(
    3,
    [
      [1, 0, c.s1m1],
      [2, 0, c.s17b],
      [1, 2, c.b7m1],
      [0, 1, c.m1s1],
    ],
    BETA_F0,
  );
  const g = gaussian(rng(seed));
  return { A, data: simulateVar(A, [1, 1, 1], Math.round(duration * DC_SFREQ), g) };
}
