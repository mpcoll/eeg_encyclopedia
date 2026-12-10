/**
 * Spatial sampling of the scalp potential, for the design-recording/montages page: 10-5 positions on
 * the template head, spherical-spline interpolation from any montage to any set of points (the
 * kernel and regularization of MNE's interpolate_bads: Perrin et al., 1989, stiffness 4, 50
 * Legendre terms, alpha 1e-5; tested against MNE in __tests__/montageSampling.test.ts), and simple
 * montage statistics. Data: public/data/montage_1005.json (data/scripts/make_montage_data.py).
 */
import type { Vec3 } from './sphereEEG';
import { DEFAULT_MONTAGES, type MontageName } from '../data/sourceModel';

export interface Montage1005 {
  names: string[];
  /** fsaverage MRI coordinates, mm. */
  pos: Vec3[];
  /** Unit vectors from the fitted sphere's centre. */
  u: Vec3[];
  thetaFromCz: number[];
  /** Positions at most this far from Cz (degrees) are inside every montage's coverage. */
  evalMaxTheta: number;
  montages: { e128: string[]; e256: string[] };
}

let cache: Promise<Montage1005> | null = null;

export function loadMontage1005(base = import.meta.env?.BASE_URL ?? '/'): Promise<Montage1005> {
  cache ??= fetch(`${base.replace(/\/?$/, '/')}data/montage_1005.json`)
    .then((r) => {
      if (!r.ok) throw new Error(`montage_1005.json: HTTP ${r.status}`);
      return r.json();
    })
    .then(parseMontage1005);
  return cache;
}

export function parseMontage1005(j: {
  names: string[];
  pos_mm: number[][];
  u: number[][];
  theta_from_cz_deg: number[];
  eval_max_theta_deg: number;
  montages: { e128: string[]; e256: string[] };
}): Montage1005 {
  return {
    names: j.names,
    pos: j.pos_mm as Vec3[],
    u: j.u as Vec3[],
    thetaFromCz: j.theta_from_cz_deg,
    evalMaxTheta: j.eval_max_theta_deg,
    montages: j.montages,
  };
}

export type DensityName = '19' | '32' | '64' | 'all' | 'e128' | 'e256';
export const DENSITY_LABELS: Record<DensityName, string> = {
  '19': '19 (10-20)',
  '32': '32',
  '64': '64',
  all: '86 (all 10-10)',
  e128: '128',
  e256: '256',
};

/** Channel names of a montage: the shared 10-10 caps, or the evenly spread 10-5 sets. */
export function montageNames(m: Montage1005, d: DensityName | MontageName): string[] {
  if (d === 'e128' || d === 'e256') return m.montages[d];
  return DEFAULT_MONTAGES[d as MontageName];
}

/* ---------- spherical splines ---------- */

const M = 4;
const N_TERMS = 50;
const ALPHA = 1e-5;
const FACT = Array.from({ length: N_TERMS }, (_, i) => {
  const n = i + 1;
  return (2 * n + 1) / (n ** M * (n + 1) ** M) / (4 * Math.PI);
});

/** Perrin's g(cos γ) = 1/4π Σ (2n+1) / (n(n+1))^4 · P_n(cos γ). */
export function gSpline(cosang: number): number {
  const x = Math.max(-1, Math.min(1, cosang));
  let p0 = 1;
  let p1 = x;
  let s = FACT[0] * p1;
  for (let n = 2; n <= N_TERMS; n++) {
    const p2 = ((2 * n - 1) * x * p1 - (n - 1) * p0) / n;
    s += FACT[n - 1] * p2;
    p0 = p1;
    p1 = p2;
  }
  return s;
}

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a: Vec3): Vec3 => {
  const r = Math.hypot(a[0], a[1], a[2]);
  return [a[0] / r, a[1] / r, a[2] / r];
};

/** Invert a small dense matrix (Gauss–Jordan with partial pivoting). */
function invert(A: Float64Array, n: number): Float64Array {
  const a = Float64Array.from(A);
  const inv = new Float64Array(n * n);
  for (let i = 0; i < n; i++) inv[i * n + i] = 1;
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r * n + c]) > Math.abs(a[piv * n + c])) piv = r;
    if (piv !== c)
      for (let k = 0; k < n; k++) {
        [a[c * n + k], a[piv * n + k]] = [a[piv * n + k], a[c * n + k]];
        [inv[c * n + k], inv[piv * n + k]] = [inv[piv * n + k], inv[c * n + k]];
      }
    const d = a[c * n + c];
    for (let k = 0; k < n; k++) {
      a[c * n + k] /= d;
      inv[c * n + k] /= d;
    }
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = a[r * n + c];
      if (f === 0) continue;
      for (let k = 0; k < n; k++) {
        a[r * n + k] -= f * a[c * n + k];
        inv[r * n + k] -= f * inv[c * n + k];
      }
    }
  }
  return inv;
}

/**
 * Interpolation matrix from electrodes to targets (both directions from the sphere centre):
 * row i gives the weights of the electrode values for target i. Null targets give null rows.
 */
export function splineWeights(electrodes: Vec3[], targets: (Vec3 | null)[]): (Float64Array | null)[] {
  const e = electrodes.map(unit);
  const n = e.length;
  const N = n + 1;
  const A = new Float64Array(N * N);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) A[i * N + j] = gSpline(dot(e[i], e[j])) + (i === j ? ALPHA : 0);
    A[i * N + n] = 1;
    A[n * N + i] = 1;
  }
  const Ainv = invert(A, N);
  return targets.map((t) => {
    if (!t) return null;
    const ut = unit(t);
    const g = new Float64Array(N);
    for (let j = 0; j < n; j++) g[j] = gSpline(dot(ut, e[j]));
    g[n] = 1;
    const w = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let k = 0; k < N; k++) s += g[k] * Ainv[k * N + j];
      w[j] = s;
    }
    return w;
  });
}

export function applyWeights(W: (Float64Array | null)[], values: ArrayLike<number>): Float64Array {
  const out = new Float64Array(W.length);
  for (let i = 0; i < W.length; i++) {
    const w = W[i];
    if (!w) {
      out[i] = NaN;
      continue;
    }
    let s = 0;
    for (let j = 0; j < w.length; j++) s += w[j] * values[j];
    out[i] = s;
  }
  return out;
}

/** Relative RMS error ‖est − true‖ / ‖true‖ over the indices given. */
export function relativeError(est: ArrayLike<number>, truth: ArrayLike<number>, idx: number[]): number {
  let num = 0;
  let den = 0;
  for (const i of idx) {
    num += (est[i] - truth[i]) ** 2;
    den += truth[i] ** 2;
  }
  return Math.sqrt(num / den);
}

/* ---------- montage statistics ---------- */

const dist = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

export interface MontageStats {
  n: number;
  /** Median distance from each electrode to its nearest neighbour (mm, straight line). */
  medianNeighbourMm: number;
  /** Largest distance from a 10-5 position (inside the 10-20 ring) to the nearest electrode (mm). */
  largestGapMm: number;
  /** Largest angle from Cz among the electrodes (degrees): how far down the head the cap reaches. */
  lowestThetaDeg: number;
}

export function montageStats(m: Montage1005, names: string[]): MontageStats {
  const idx = names.map((n) => m.names.indexOf(n));
  if (idx.some((i) => i < 0)) throw new Error('montageStats: unknown electrode');
  const nn = idx.map((i) => Math.min(...idx.filter((j) => j !== i).map((j) => dist(m.pos[i], m.pos[j]))));
  nn.sort((a, b) => a - b);
  const median = nn.length % 2 ? nn[(nn.length - 1) / 2] : (nn[nn.length / 2 - 1] + nn[nn.length / 2]) / 2;
  let gap = 0;
  for (let k = 0; k < m.names.length; k++) {
    if (m.thetaFromCz[k] > m.evalMaxTheta + 1e-9) continue;
    gap = Math.max(gap, Math.min(...idx.map((i) => dist(m.pos[k], m.pos[i]))));
  }
  return { n: names.length, medianNeighbourMm: median, largestGapMm: gap, lowestThetaDeg: Math.max(...idx.map((i) => m.thetaFromCz[i])) };
}

/** Indices of the 10-5 positions not in the montage and inside every montage's coverage. */
export function heldOut(m: Montage1005, names: string[]): number[] {
  const inMontage = new Set(names);
  const out: number[] = [];
  for (let k = 0; k < m.names.length; k++)
    if (!inMontage.has(m.names[k]) && m.thetaFromCz[k] <= m.evalMaxTheta + 1e-9) out.push(k);
  return out;
}
