/** Build-time helpers for the evoked/induced/ongoing figures: deterministic signals and SVG paths. */
import { rng } from '../../../lib/dsp/random';

export const N = 400;
export const T0 = -0.2;
export const T1 = 0.8;
export const times = Array.from({ length: N }, (_, i) => T0 + ((T1 - T0) * i) / (N - 1));

export function makeRand(seed: number) {
  return rng(seed);
}

/** Smooth evoked response: P1–N1–P2-like sum of Gaussians, peak about 1. */
export function evoked(t: number): number {
  const g = (mu: number, sd: number, a: number) => a * Math.exp(-0.5 * ((t - mu) / sd) ** 2);
  return g(0.1, 0.02, 0.6) + g(0.17, 0.03, -1.0) + g(0.27, 0.045, 0.8);
}

/** Gaussian envelope. */
export function env(t: number, mu: number, sd: number): number {
  return Math.exp(-0.5 * ((t - mu) / sd) ** 2);
}

/** Map a series to an SVG path inside a box. */
export function path(ys: number[], x0: number, w: number, yMid: number, scale: number): string {
  return ys
    .map((y, i) => `${i ? 'L' : 'M'}${(x0 + (w * i) / (ys.length - 1)).toFixed(1)},${(yMid - y * scale).toFixed(1)}`)
    .join('');
}

/** Closed area path from a baseline (for power envelopes). */
export function area(ys: number[], x0: number, w: number, yBase: number, scale: number): string {
  const line = ys
    .map((y, i) => `L${(x0 + (w * i) / (ys.length - 1)).toFixed(1)},${(yBase - y * scale).toFixed(1)}`)
    .join('');
  return `M${x0},${yBase}${line}L${x0 + w},${yBase}Z`;
}

/** x coordinate of time t in a box. */
export function xAt(t: number, x0: number, w: number): number {
  return x0 + (w * (t - T0)) / (T1 - T0);
}

export function mean(rows: number[][]): number[] {
  const out = new Array(rows[0].length).fill(0);
  for (const r of rows) r.forEach((v, i) => (out[i] += v / rows.length));
  return out;
}
