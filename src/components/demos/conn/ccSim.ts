/**
 * Simulation arena for analysis/compare-connectivity: two sensors x and y in seven scenarios
 * (no coupling, volume conduction, zero-lag coupling, lagged coupling, …), every connectivity
 * measure of the site computed on the same simulated recording, and a null distribution from the
 * no-coupling scenario to decide which measures "fire".
 *
 * Time-domain model at 100 Hz (2-s epochs cut from one continuous recording):
 *   s1, s2: independent AR(2) alpha oscillators (10 Hz, unit variance)
 *   source X = ampX · s1
 *   source Y = √(1 − c²) · s2 + c · s1(t − lag)            (coupling c, Y lags X)
 *   x = X + m · Y + σx · n1,   y = Y + m · X + σy · n2       (symmetric zero-lag mixing m)
 */
import { gaussian, rng } from '../../../lib/dsp/random';
import { bandAverage, multitaperCoefs, spectralConnectivity, type ConnMethod } from '../../../lib/dsp/connectivity';
import { aecMatrix, bandAnalytic } from '../../../lib/dsp/envelope';
import { grangerTime } from '../../../lib/dsp/directed';

export const CC_SFREQ = 100;
export const CC_EPOCH = 200; // samples (2 s)
export const CC_BAND: [number, number] = [8, 12];
export const CC_F0 = 10;
export const CC_R = 0.96; // AR(2) pole radius: a peak about 1.3 Hz wide
export const CC_ORDER = 10; // VAR model order for Granger causality (100 ms)
export const CC_NOISE = 0.5; // sensor noise SD, relative to a unit-variance source
export const CC_MT_BANDWIDTH = 2; // multitaper bandwidth (Hz): 3 tapers on 2-s epochs

export interface ScenarioParams {
  coupling: number;
  lagMs: number;
  mix: number;
  ampX: number;
  noiseX: number;
  noiseY: number;
}

export type ScenarioId = 'none' | 'vc' | 'zero' | 'lagged' | 'laggedvc' | 'power' | 'noise';

export interface Scenario {
  id: ScenarioId;
  label: string;
  /** True interaction between the sources? */
  truth: string;
  params: (u: { mix: number; coupling: number; lagMs: number }) => ScenarioParams;
}

const base = { coupling: 0, lagMs: 0, mix: 0, ampX: 1, noiseX: CC_NOISE, noiseY: CC_NOISE };

export const SCENARIOS: Scenario[] = [
  { id: 'none', label: 'No coupling, no mixing', truth: 'none', params: () => ({ ...base }) },
  { id: 'vc', label: 'Volume conduction only', truth: 'none', params: (u) => ({ ...base, mix: u.mix }) },
  { id: 'zero', label: 'Zero-lag coupling', truth: 'X ↔ Y, lag 0', params: (u) => ({ ...base, coupling: u.coupling }) },
  { id: 'lagged', label: 'Lagged coupling', truth: 'X → Y', params: (u) => ({ ...base, coupling: u.coupling, lagMs: u.lagMs }) },
  { id: 'laggedvc', label: 'Lagged coupling + volume conduction', truth: 'X → Y', params: (u) => ({ ...base, coupling: u.coupling, lagMs: u.lagMs, mix: u.mix }) },
  { id: 'power', label: 'Volume conduction, X 3× stronger', truth: 'none', params: (u) => ({ ...base, mix: u.mix, ampX: 3 }) },
  { id: 'noise', label: 'Volume conduction, y 3× noisier', truth: 'none', params: (u) => ({ ...base, mix: u.mix, noiseY: 3 * CC_NOISE }) },
];

export type MeasureId = ConnMethod | 'aec' | 'aecOrth' | 'gcXY' | 'gcYX';

export const SPECTRAL: ConnMethod[] = ['coh', 'imcoh', 'lagged', 'plv', 'ppc', 'pli', 'wpli', 'wpli2_debiased'];

export const MEASURES: { id: MeasureId; short: string; long: string }[] = [
  { id: 'coh', short: 'Coh', long: 'Coherence (|coherency|)' },
  { id: 'imcoh', short: '|ImC|', long: 'Imaginary coherency (absolute value)' },
  { id: 'lagged', short: 'Lag C', long: 'Lagged coherence' },
  { id: 'plv', short: 'PLV', long: 'Phase-locking value' },
  { id: 'ppc', short: 'PPC', long: 'Pairwise phase consistency' },
  { id: 'pli', short: 'PLI', long: 'Phase lag index' },
  { id: 'wpli', short: 'wPLI', long: 'Weighted phase lag index' },
  { id: 'wpli2_debiased', short: 'dwPLI', long: 'Debiased squared wPLI' },
  { id: 'aec', short: 'AEC', long: 'Amplitude envelope correlation' },
  { id: 'aecOrth', short: 'oAEC', long: 'Orthogonalized envelope correlation' },
  { id: 'gcXY', short: 'GC x→y', long: 'Granger causality from x to y' },
  { id: 'gcYX', short: 'GC y→x', long: 'Granger causality from y to x' },
];

/** AR(2) oscillator at f0 with pole radius r, scaled to unit variance (after a burn-in). */
export function ar2(n: number, randn: () => number, f0 = CC_F0, r = CC_R, sfreq = CC_SFREQ): Float64Array {
  const a1 = 2 * r * Math.cos((2 * Math.PI * f0) / sfreq);
  const a2 = -r * r;
  const burn = 300;
  const out = new Float64Array(n);
  let y1 = 0;
  let y2 = 0;
  for (let t = -burn; t < n; t++) {
    const y = a1 * y1 + a2 * y2 + randn();
    y2 = y1;
    y1 = y;
    if (t >= 0) out[t] = y;
  }
  // Theoretical variance of an AR(2) process with unit innovations.
  const v = ((1 - a2) / (1 + a2)) / ((1 - a2) ** 2 - a1 * a1);
  const s = 1 / Math.sqrt(v);
  for (let t = 0; t < n; t++) out[t] *= s;
  return out;
}

export interface SimRecording {
  x: Float64Array;
  y: Float64Array;
  epochs: Float64Array[][]; // [epoch][2][time]
}

/** One continuous recording of nEpochs × 2 s, cut into epochs. Random draws: s1, s2, n1, n2 in that order. */
export function simulateRecording(p: ScenarioParams, nEpochs: number, seed: number): SimRecording {
  const g = gaussian(rng(seed));
  const lag = Math.round((p.lagMs / 1000) * CC_SFREQ);
  const T = nEpochs * CC_EPOCH;
  const s1full = ar2(T + lag, g);
  const s2 = ar2(T, g);
  const r = Math.sqrt(Math.max(0, 1 - p.coupling * p.coupling));
  const x = new Float64Array(T);
  const y = new Float64Array(T);
  for (let t = 0; t < T; t++) {
    const X = p.ampX * s1full[t + lag];
    const Y = r * s2[t] + p.coupling * s1full[t];
    x[t] = X + p.mix * Y;
    y[t] = Y + p.mix * X;
  }
  for (let t = 0; t < T; t++) x[t] += p.noiseX * g();
  for (let t = 0; t < T; t++) y[t] += p.noiseY * g();
  const epochs: Float64Array[][] = [];
  for (let e = 0; e < nEpochs; e++) epochs.push([x.subarray(e * CC_EPOCH, (e + 1) * CC_EPOCH), y.subarray(e * CC_EPOCH, (e + 1) * CC_EPOCH)]);
  return { x, y, epochs };
}

/** Every measure on one recording. */
export function allMeasures(rec: SimRecording): Record<MeasureId, number> {
  const coefs = multitaperCoefs(rec.epochs, CC_SFREQ, { fmin: CC_BAND[0], fmax: CC_BAND[1], bandwidth: CC_MT_BANDWIDTH });
  const res = spectralConnectivity(coefs, SPECTRAL);
  const out = {} as Record<MeasureId, number>;
  for (const m of SPECTRAL) {
    const v = bandAverage(res[m], CC_BAND)[0][0];
    out[m] = m === 'imcoh' ? Math.abs(v) : v;
  }
  const ax = bandAnalytic(rec.x, CC_SFREQ, CC_BAND[0], CC_BAND[1]);
  const ay = bandAnalytic(rec.y, CC_SFREQ, CC_BAND[0], CC_BAND[1]);
  out.aec = aecMatrix([ax, ay])[1];
  out.aecOrth = aecMatrix([ax, ay], { orthogonalize: 'pairwise' })[1];
  out.gcXY = grangerTime(rec.epochs, CC_ORDER, 1, 0);
  out.gcYX = grangerTime(rec.epochs, CC_ORDER, 0, 1);
  return out;
}

/** 95th percentile (nearest rank) of a sample. */
export function p95(v: number[]): number {
  const s = v.slice().sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.ceil(0.95 * s.length) - 1)];
}
