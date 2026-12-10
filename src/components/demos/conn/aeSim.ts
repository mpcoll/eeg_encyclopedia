/**
 * Simulations for the amplitude-envelope-correlation page. Random numbers come from
 * src/lib/dsp/random.ts in a fixed order, and band-limited noise from bandNoise (FFT mask), so
 * the Python code panels, which port both, reproduce the browser's numbers.
 */
import { bandNoise } from '../../../lib/dsp/simulate';
import { gaussian, rng } from '../../../lib/dsp/random';
import { bandAnalytic, type Analytic, aecMatrix } from '../../../lib/dsp/envelope';
import { coherency } from '../../../lib/dsp/sourceAnalysis';

export const AE_SFREQ = 100;
export const AE_BAND: [number, number] = [8, 13];
/** Sensor noise SD relative to the unit-SD sources. */
export const AE_NOISE = 0.3;
/** Delay of the lagged copy (s): a quarter of a 10 Hz cycle. */
export const AE_LAG = 0.025;

export type AECoupling = 'none' | 'envelope' | 'zerolag' | 'lagged';

export interface AESources {
  s1: Float64Array;
  s2: Float64Array;
  na: Float64Array;
  nb: Float64Array;
}

function unitSd(x: Float64Array): Float64Array {
  let m = 0;
  for (const v of x) m += v;
  m /= x.length;
  let s = 0;
  for (const v of x) s += (v - m) ** 2;
  s = Math.sqrt(s / x.length) || 1;
  return x.map((v) => (v - m) / s);
}

/**
 * Two alpha-band sources with slowly fluctuating amplitudes. Draw order: carrier 1 (7–13 Hz),
 * carrier 2, slow log-amplitude 1 (0.02–0.4 Hz), slow log-amplitude 2, sensor noise a, sensor
 * noise b (1–45 Hz), each a bandNoise call of n samples.
 *   none:     s2 = e^{u2/2} c2
 *   envelope: s2 = e^{(ρ u1 + √(1−ρ²) u2)/2} c2   (shared amplitude, independent phase)
 *   zerolag:  s2 = ρ s1 + √(1−ρ²) e^{u2/2} c2     (a zero-lag copy)
 *   lagged:   s2 = ρ s1(t − 25 ms) + √(1−ρ²) e^{u2/2} c2
 * with s1 = e^{u1/2} c1; s1 and s2 are then scaled to unit SD.
 */
export function simulateSources(duration: number, coupling: AECoupling, rho: number, seed: number): AESources {
  const n = Math.round(duration * AE_SFREQ);
  const g = gaussian(rng(seed));
  const c1 = bandNoise(n, AE_SFREQ, 7, 13, g);
  const c2 = bandNoise(n, AE_SFREQ, 7, 13, g);
  const u1 = bandNoise(n, AE_SFREQ, 0.02, 0.4, g);
  const u2 = bandNoise(n, AE_SFREQ, 0.02, 0.4, g);
  const na = bandNoise(n, AE_SFREQ, 1, 45, g);
  const nb = bandNoise(n, AE_SFREQ, 1, 45, g);
  const s1 = c1.map((c, t) => Math.exp(u1[t] / 2) * c);
  const q = Math.sqrt(Math.max(0, 1 - rho * rho));
  let s2: Float64Array;
  if (coupling === 'envelope') s2 = c2.map((c, t) => Math.exp((rho * u1[t] + q * u2[t]) / 2) * c);
  else {
    const own = c2.map((c, t) => Math.exp(u2[t] / 2) * c);
    if (coupling === 'none') s2 = own;
    else {
      const lag = coupling === 'lagged' ? Math.round(AE_LAG * AE_SFREQ) : 0;
      const s1u = unitSd(s1);
      const ownU = unitSd(own);
      s2 = ownU.map((v, t) => rho * (t - lag >= 0 ? s1u[t - lag] : 0) + q * v);
    }
  }
  return { s1: unitSd(s1), s2: unitSd(s2), na, nb };
}

export interface AEAnalytic {
  s1: Analytic;
  s2: Analytic;
  na: Analytic;
  nb: Analytic;
}

/** Band-pass and analytic signal of each component (the sensors are linear mixtures of them). */
export function analyticComponents(src: AESources): AEAnalytic {
  const f = (x: Float64Array) => bandAnalytic(x, AE_SFREQ, AE_BAND[0], AE_BAND[1]);
  return { s1: f(src.s1), s2: f(src.s2), na: f(src.na), nb: f(src.nb) };
}

/** Sensors a = s1 + m s2 + σ na, b = s2 + m s1 + σ nb (in the analytic domain, which is linear). */
export function mixSensors(A: AEAnalytic, m: number): { a: Analytic; b: Analytic } {
  const n = A.s1.re.length;
  const a = { re: new Float64Array(n), im: new Float64Array(n) };
  const b = { re: new Float64Array(n), im: new Float64Array(n) };
  for (let t = 0; t < n; t++) {
    a.re[t] = A.s1.re[t] + m * A.s2.re[t] + AE_NOISE * A.na.re[t];
    a.im[t] = A.s1.im[t] + m * A.s2.im[t] + AE_NOISE * A.na.im[t];
    b.re[t] = A.s2.re[t] + m * A.s1.re[t] + AE_NOISE * A.nb.re[t];
    b.im[t] = A.s2.im[t] + m * A.s1.im[t] + AE_NOISE * A.nb.im[t];
  }
  return { a, b };
}

export interface PairMeasures {
  plain: number;
  orth: number;
  coh: number;
  icoh: number;
}

export function pairMeasures(a: Analytic, b: Analytic): PairMeasures {
  const plain = aecMatrix([a, b])[1];
  const orth = aecMatrix([a, b], { orthogonalize: 'pairwise' })[1];
  const c = coherency(a, b);
  return { plain, orth, coh: Math.hypot(c.re, c.im), icoh: Math.abs(c.im) };
}

/**
 * Chance range from circular-shift surrogates: b is shifted by k·n/(K+1) samples (k = 1..K, at
 * least 10 s), which keeps each signal's own structure and destroys their alignment. Returns the
 * 95th percentile of |AEC| for plain and orthogonalized AEC.
 */
export function shiftNull(a: Analytic, b: Analytic, K = 39): { plain: number; orth: number } {
  const n = a.re.length;
  const plains: number[] = [];
  const orths: number[] = [];
  for (let k = 1; k <= K; k++) {
    const s = Math.round((k * n) / (K + 1));
    const bs = { re: new Float64Array(n), im: new Float64Array(n) };
    for (let t = 0; t < n; t++) {
      bs.re[t] = b.re[(t + s) % n];
      bs.im[t] = b.im[(t + s) % n];
    }
    plains.push(Math.abs(aecMatrix([a, bs])[1]));
    orths.push(Math.abs(aecMatrix([a, bs], { orthogonalize: 'pairwise' })[1]));
  }
  const q = (v: number[]) => v.sort((x, y) => x - y)[Math.ceil(0.95 * v.length) - 1];
  return { plain: q(plains), orth: q(orths) };
}

/* ---------------------------------------------------------------- Bruns et al. (2000) demo */

export const BR_SFREQ = 250;
export const BR_NOISE = 0.3;

/**
 * Two signals whose amplitudes share a slow fluctuation but whose carriers are independent.
 * Draw order: carrier x (band bx), carrier y (band by), slow log-amplitude shared, own x, own y
 * (0.05–1 Hz), noise x, noise y (1–100 Hz). x = unitSd(e^{0.6(√ρ·u + √(1−ρ)·ux)} cx) + 0.3 nx, y likewise.
 */
export function simulateBruns(duration: number, rho: number, bx: [number, number], by: [number, number], seed: number) {
  const n = Math.round(duration * BR_SFREQ);
  const g = gaussian(rng(seed));
  const cx = bandNoise(n, BR_SFREQ, bx[0], bx[1], g);
  const cy = bandNoise(n, BR_SFREQ, by[0], by[1], g);
  const u = bandNoise(n, BR_SFREQ, 0.05, 1, g);
  const ux = bandNoise(n, BR_SFREQ, 0.05, 1, g);
  const uy = bandNoise(n, BR_SFREQ, 0.05, 1, g);
  const a = Math.sqrt(rho);
  const b = Math.sqrt(1 - rho);
  const nx = bandNoise(n, BR_SFREQ, 1, 100, g);
  const ny = bandNoise(n, BR_SFREQ, 1, 100, g);
  const sx = unitSd(cx.map((c, t) => Math.exp(0.6 * (a * u[t] + b * ux[t])) * c));
  const sy = unitSd(cy.map((c, t) => Math.exp(0.6 * (a * u[t] + b * uy[t])) * c));
  // Plus independent broadband noise (1–100 Hz, SD BR_NOISE), so every frequency has some power.
  const x = sx.map((v, t) => v + BR_NOISE * nx[t]);
  const y = sy.map((v, t) => v + BR_NOISE * ny[t]);
  return { x, y };
}
