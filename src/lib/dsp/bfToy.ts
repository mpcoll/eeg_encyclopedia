/**
 * A beamformer on the toy head of the "The inverse problem" page (toyInverse.ts): 61 radial sources on
 * an arc 2 cm below the scalp, electrodes on the scalp arc, average-referenced leadfield in µV per nA·m.
 * Used by the first demo of source/beamformers.
 *
 * Two active sources, a target (RMS amplitude a1) and a second source (a2), with correlation ρ between
 * their time courses, plus white noise of standard deviation σ at every electrode. The exact data
 * covariance is
 *   C = a1² g1 g1ᵀ + a2² g2 g2ᵀ + ρ a1 a2 (g1 g2ᵀ + g2 g1ᵀ) + σ² I,
 * and the LCMV weights for a location with leadfield g are w = C⁻¹ g / (gᵀ C⁻¹ g) (unit gain).
 * The fixed filter for comparison uses the leadfield alone, w = g / (gᵀ g): the same unit gain, but
 * weights that do not depend on the data.
 *
 * The beam pattern of a filter is its gain wᵀ g(r) for a unit source at every location r.
 *
 * Mirrored in NumPy (leadfield from MNE) by data/scripts/make_bf_toy_fixtures.py; tested in
 * src/lib/dsp/__tests__/bfToy.test.ts.
 */
import type { Mat } from './ica';
import { gaussian, rng } from './random';

export interface TwoSources {
  /** Indices of the target and the second source on the arc (0–60). */
  target: number;
  second: number;
  /** RMS amplitudes (nA·m). */
  a1: number;
  a2: number;
  /** Correlation between the two time courses (−1 to 1). */
  rho: number;
  /** Noise standard deviation at each electrode (µV). */
  sigma: number;
}

/** Column j of a leadfield stored as rows (M × N). */
export function column(L: Mat, j: number): Float64Array {
  return Float64Array.from(L, (row) => row[j]);
}

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

/** Exact data covariance (M × M, row-major, µV²). */
export function dataCov(L: Mat, p: TwoSources): Float64Array {
  const M = L.length;
  const g1 = column(L, p.target);
  const g2 = column(L, p.second);
  const c12 = p.rho * p.a1 * p.a2;
  const C = new Float64Array(M * M);
  for (let i = 0; i < M; i++)
    for (let k = 0; k < M; k++)
      C[i * M + k] = p.a1 * p.a1 * g1[i] * g1[k] + p.a2 * p.a2 * g2[i] * g2[k] + c12 * (g1[i] * g2[k] + g2[i] * g1[k]) + (i === k ? p.sigma * p.sigma : 0);
  return C;
}

/** Solve C x = b for a symmetric positive-definite C (Cholesky). */
export function solveSpd(C: ArrayLike<number>, b: ArrayLike<number>): Float64Array {
  const n = b.length;
  const Lc = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = C[i * n + j];
      for (let k = 0; k < j; k++) s -= Lc[i * n + k] * Lc[j * n + k];
      if (i === j) {
        if (s <= 0) throw new Error('solveSpd: matrix is not positive definite');
        Lc[i * n + i] = Math.sqrt(s);
      } else Lc[i * n + j] = s / Lc[j * n + j];
    }
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= Lc[i * n + k] * y[k];
    y[i] = s / Lc[i * n + i];
  }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i];
    for (let k = i + 1; k < n; k++) s -= Lc[k * n + i] * x[k];
    x[i] = s / Lc[i * n + i];
  }
  return x;
}

/** Unit-gain LCMV weights for leadfield column g: C⁻¹ g / (gᵀ C⁻¹ g). */
export function lcmvWeights(C: ArrayLike<number>, g: ArrayLike<number>): Float64Array {
  const x = solveSpd(C, g);
  const s = dot(g, x);
  return x.map((v) => v / s);
}

/** Fixed (data-independent) unit-gain weights: g / (gᵀ g). */
export function fixedWeights(g: ArrayLike<number>): Float64Array {
  const s = dot(g, g);
  return Float64Array.from(g, (v) => v / s);
}

/** Beam pattern: the gain wᵀ g(r) of the filter for a unit source at each location of the arc. */
export function beamPattern(L: Mat, w: ArrayLike<number>): Float64Array {
  const N = L[0].length;
  const out = new Float64Array(N);
  for (let i = 0; i < L.length; i++) {
    const row = L[i];
    for (let j = 0; j < N; j++) out[j] += w[i] * row[j];
  }
  return out;
}

export interface OutputPower {
  /** Gains at the target (1 by construction) and at the second source. */
  gain1: number;
  gain2: number;
  /** Variance of the filter output (nA·m²) and its parts: target, second source, their cross term, noise. */
  target: number;
  second: number;
  cross: number;
  noise: number;
  total: number;
}

/** Variance of the filter output for the model, split into its parts (they add up to total). */
export function outputPower(L: Mat, w: ArrayLike<number>, p: TwoSources): OutputPower {
  const gain1 = dot(w, column(L, p.target));
  const gain2 = dot(w, column(L, p.second));
  const target = (p.a1 * gain1) ** 2;
  const second = (p.a2 * gain2) ** 2;
  const cross = 2 * p.rho * p.a1 * p.a2 * gain1 * gain2;
  const noise = p.sigma * p.sigma * dot(w, w);
  return { gain1, gain2, target, second, cross, noise, total: target + second + cross + noise };
}

/**
 * Unit-RMS, zero-mean time courses with correlation exactly ρ over the n samples: the target is a slow
 * evoked-like wave, the second source mixes it with a 11 Hz oscillation made orthogonal to it.
 */
export function sourceTimeCourses(n: number, fs: number, rho: number): { t: Float64Array; s1: Float64Array; s2: Float64Array } {
  const t = Float64Array.from({ length: n }, (_, i) => i / fs);
  const dur = n / fs;
  const bump = (c: number, w: number) => (x: number) => Math.exp(-0.5 * ((x - c) / w) ** 2);
  const b1 = bump(0.3 * dur, 0.05 * dur);
  const b2 = bump(0.55 * dur, 0.08 * dur);
  const raw1 = t.map((x) => -b1(x) + 0.8 * b2(x));
  const raw2 = t.map((x) => Math.sin(2 * Math.PI * 11 * x + 0.4) * (0.6 + 0.4 * Math.cos(2 * Math.PI * 0.7 * x)));
  const centre = (x: Float64Array) => {
    const m = x.reduce((a, b) => a + b, 0) / n;
    return x.map((v) => v - m);
  };
  const unit = (x: Float64Array) => {
    const r = Math.sqrt(dot(x, x) / n);
    return x.map((v) => v / r);
  };
  const s1 = unit(centre(raw1));
  const z0 = centre(raw2);
  const proj = dot(z0, s1) / dot(s1, s1);
  const z = unit(z0.map((v, i) => v - proj * s1[i]));
  const c = Math.max(-1, Math.min(1, rho));
  const s2 = s1.map((v, i) => c * v + Math.sqrt(1 - c * c) * z[i]);
  return { t, s1, s2 };
}

/**
 * Filter output over time: w applied to the electrode data a1 s1 g1 + a2 s2 g2 + noise, with white
 * Gaussian noise of standard deviation σ at each electrode (seeded).
 */
export function filterOutput(L: Mat, w: ArrayLike<number>, p: TwoSources, s1: ArrayLike<number>, s2: ArrayLike<number>, seed = 3): Float64Array {
  const M = L.length;
  const g1 = column(L, p.target);
  const g2 = column(L, p.second);
  const gauss = gaussian(rng(seed));
  const k1 = p.a1 * dot(w, g1);
  const k2 = p.a2 * dot(w, g2);
  const out = new Float64Array(s1.length);
  for (let t = 0; t < s1.length; t++) {
    let noise = 0;
    for (let i = 0; i < M; i++) noise += w[i] * p.sigma * gauss();
    out[t] = k1 * s1[t] + k2 * s2[t] + noise;
  }
  return out;
}
