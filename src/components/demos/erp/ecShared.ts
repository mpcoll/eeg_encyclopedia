/**
 * Shared helpers for the demos on the analysis/erp-components page: simulated ERP components
 * (Gaussian-shaped deflections), their sum, and simple peak picking.
 */

export interface Component {
  name: string;
  /** Peak latency (ms). */
  lat: number;
  /** Width: standard deviation of the Gaussian (ms). */
  sd: number;
  /** Amplitude at the peak (µV, signed). */
  amp: number;
}

/** Time axis in ms, from t0 to t1 in steps of dt. */
export function timeAxis(t0: number, t1: number, dt: number): number[] {
  const n = Math.round((t1 - t0) / dt) + 1;
  return Array.from({ length: n }, (_, i) => t0 + i * dt);
}

export function componentWave(c: Component, t: number[]): number[] {
  return t.map((x) => c.amp * Math.exp(-0.5 * ((x - c.lat) / c.sd) ** 2));
}

export function sumWaves(waves: number[][]): number[] {
  return waves[0].map((_, i) => waves.reduce((s, w) => s + w[i], 0));
}

/** Largest positive (sign = 1) or negative (sign = −1) value in [t0, t1]: latency (ms) and amplitude (µV). */
export function peakIn(t: number[], y: number[], t0: number, t1: number, sign: 1 | -1) {
  let best = -Infinity;
  let bi = -1;
  for (let i = 0; i < t.length; i++) {
    if (t[i] < t0 || t[i] > t1) continue;
    const v = sign * y[i];
    if (v > best) {
      best = v;
      bi = i;
    }
  }
  return bi < 0 ? { lat: NaN, amp: NaN } : { lat: t[bi], amp: y[bi] };
}

/** Mean of y in [t0, t1]. */
export function meanIn(t: number[], y: number[], t0: number, t1: number): number {
  let s = 0;
  let n = 0;
  for (let i = 0; i < t.length; i++)
    if (t[i] >= t0 && t[i] <= t1) {
      s += y[i];
      n++;
    }
  return n ? s / n : NaN;
}

/** Deterministic pseudo-random numbers (mulberry32) and Gaussian draws. */
export function rng(seed: number) {
  let a = seed >>> 0;
  const uniform = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let x = a;
    x = Math.imul(x ^ (x >>> 15), x | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
  const gauss = () => {
    let u = 0;
    while (u === 0) u = uniform();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * uniform());
  };
  return { uniform, gauss };
}
