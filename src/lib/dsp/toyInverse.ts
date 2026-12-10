/**
 * A small, exact inverse problem for the "The inverse problem" page.
 *
 * The head is MNE's four-shell sphere (sphereEEG.ts). Sources are radial dipoles on one arc of
 * "cortex" 2 cm below the scalp, in the vertical plane through the vertex; electrodes sit on the
 * same arc of the scalp. The leadfield is average-referenced, in µV per nA·m.
 *
 * Everything is small (≤ 32 electrodes, 61 sources), so every quantity is computed exactly:
 * - singular values and the null space of the leadfield,
 * - Gaussian-prior (Tikhonov) estimates j = C Lᵀ (L C Lᵀ + λ I)⁺ d, which include the minimum-norm
 *   estimate (C = I) and a smoothness prior (C = Gaussian kernel along the cortex),
 * - an L1 (sparsity) estimate with FISTA,
 * - a few-dipole fit by exhaustive search over 1, 2 or 3 source positions,
 * - the regularization that fits the data to the noise level (discrepancy principle).
 */
import { FOUR_SHELL, spherePotential, type Vec3 } from './sphereEEG';
import { eigSym, type Mat } from './ica';

export const CORTEX_RADIUS = 0.07;
export const SCALP_RADIUS = 0.09;
/** Source angles (degrees from the vertex), every 2.5° from −75° to 75°: 61 sources about 3 mm apart. */
export const SOURCE_DEG = Array.from({ length: 61 }, (_, i) => -75 + 2.5 * i);
/** Distance along the cortex between neighbouring sources (m). */
export const SOURCE_SPACING = (2.5 * Math.PI * CORTEX_RADIUS) / 180;

/** Electrode angles (degrees), evenly spaced from −80° to 80°. */
export function electrodeDeg(m: number): number[] {
  return Array.from({ length: m }, (_, i) => -80 + (160 * i) / (m - 1));
}

const rad = (d: number) => (d * Math.PI) / 180;

/** Average-referenced leadfield, M × N, µV per nA·m (radial dipoles). */
export function toyLeadfield(nElec: number, srcDeg: number[] = SOURCE_DEG): Mat {
  const el: Vec3[] = electrodeDeg(nElec).map((d) => [SCALP_RADIUS * Math.sin(rad(d)), 0, SCALP_RADIUS * Math.cos(rad(d))]);
  const L: Mat = Array.from({ length: nElec }, () => new Float64Array(srcDeg.length));
  srcDeg.forEach((d, j) => {
    const u: Vec3 = [Math.sin(rad(d)), 0, Math.cos(rad(d))];
    const v = spherePotential([u[0] * CORTEX_RADIUS, 0, u[2] * CORTEX_RADIUS], [u[0] * 1e-9, 0, u[2] * 1e-9], el, FOUR_SHELL);
    const mean = v.reduce((a, b) => a + b, 0) / nElec;
    for (let i = 0; i < nElec; i++) L[i][j] = (v[i] - mean) * 1e6;
  });
  return L;
}

export function apply(L: Mat, j: ArrayLike<number>): Float64Array {
  const out = new Float64Array(L.length);
  for (let i = 0; i < L.length; i++) {
    let s = 0;
    const r = L[i];
    for (let k = 0; k < r.length; k++) s += r[k] * j[k];
    out[i] = s;
  }
  return out;
}

export function norm(x: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return Math.sqrt(s);
}

export function sub(a: ArrayLike<number>, b: ArrayLike<number>): Float64Array {
  return Float64Array.from({ length: a.length }, (_, i) => a[i] - b[i]);
}

export function correlation(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let ab = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i++) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  return aa > 0 && bb > 0 ? ab / Math.sqrt(aa * bb) : 0;
}

/** Relative tolerance below which an eigenvalue of L Lᵀ counts as zero. */
const RANK_TOL = 1e-12;

/** Singular value decomposition L = U S Vᵀ restricted to nonzero singular values (via eig of L Lᵀ). */
export function svd(L: Mat): { s: Float64Array; U: Mat; V: Mat; rank: number } {
  const M = L.length;
  const N = L[0].length;
  const K: Mat = Array.from({ length: M }, () => new Float64Array(M));
  for (let a = 0; a < M; a++)
    for (let b = a; b < M; b++) {
      let s = 0;
      for (let k = 0; k < N; k++) s += L[a][k] * L[b][k];
      K[a][b] = s;
      K[b][a] = s;
    }
  const { values, vectors } = eigSym(K);
  const rank = values.filter((v) => v > RANK_TOL * values[0]).length;
  const s = Float64Array.from({ length: rank }, (_, k) => Math.sqrt(values[k]));
  const U: Mat = Array.from({ length: M }, (_, i) => Float64Array.from({ length: rank }, (_, k) => vectors[i][k]));
  // V = Lᵀ U S⁻¹ (N × rank)
  const V: Mat = Array.from({ length: N }, () => new Float64Array(rank));
  for (let k = 0; k < rank; k++)
    for (let n = 0; n < N; n++) {
      let acc = 0;
      for (let i = 0; i < M; i++) acc += L[i][n] * U[i][k];
      V[n][k] = acc / s[k];
    }
  return { s, U, V, rank };
}

/** Projection of x onto the null space of L: x − V Vᵀ x. */
export function nullProject(V: Mat, x: ArrayLike<number>): Float64Array {
  const N = V.length;
  const r = V[0].length;
  const c = new Float64Array(r);
  for (let k = 0; k < r; k++) for (let n = 0; n < N; n++) c[k] += V[n][k] * x[n];
  return Float64Array.from({ length: N }, (_, n) => {
    let s = 0;
    for (let k = 0; k < r; k++) s += V[n][k] * c[k];
    return x[n] - s;
  });
}

/** A Gaussian bump along the cortex centred at `centerDeg`, with standard deviation `sdM` (m) of arc length, peak 1. */
export function bump(centerDeg: number, sdM: number, srcDeg: number[] = SOURCE_DEG): Float64Array {
  return Float64Array.from(srcDeg, (d) => {
    const dist = (rad(d - centerDeg) * CORTEX_RADIUS) / sdM;
    return Math.exp(-0.5 * dist * dist);
  });
}

/** Prior covariance of a smoothness prior: Gaussian kernel with length scale `sdM` (m) along the cortex. */
export function smoothCov(sdM: number, srcDeg: number[] = SOURCE_DEG): Mat {
  return srcDeg.map((di) =>
    Float64Array.from(srcDeg, (dj) => {
      const dist = (rad(di - dj) * CORTEX_RADIUS) / sdM;
      return Math.exp(-0.5 * dist * dist);
    }),
  );
}

/**
 * Precomputed pieces of a Gaussian-prior estimate for one leadfield and prior covariance C
 * (C = null means the identity, i.e. the minimum-norm estimate).
 */
export interface GaussPrior {
  L: Mat;
  /** C Lᵀ, N × M. */
  CLt: Mat;
  /** Eigen-decomposition of L C Lᵀ. */
  values: Float64Array;
  vectors: Mat;
  rank: number;
}

export function gaussPrior(L: Mat, C: Mat | null): GaussPrior {
  const M = L.length;
  const N = L[0].length;
  const CLt: Mat = Array.from({ length: N }, () => new Float64Array(M));
  for (let n = 0; n < N; n++)
    for (let i = 0; i < M; i++) {
      if (!C) {
        CLt[n][i] = L[i][n];
        continue;
      }
      let s = 0;
      const cn = C[n];
      const li = L[i];
      for (let k = 0; k < N; k++) s += cn[k] * li[k];
      CLt[n][i] = s;
    }
  const K: Mat = Array.from({ length: M }, () => new Float64Array(M));
  for (let a = 0; a < M; a++)
    for (let b = a; b < M; b++) {
      let s = 0;
      for (let n = 0; n < N; n++) s += L[a][n] * CLt[n][b];
      K[a][b] = s;
      K[b][a] = s;
    }
  const { values, vectors } = eigSym(K);
  const rank = values.filter((v) => v > RANK_TOL * values[0]).length;
  return { L, CLt, values, vectors, rank };
}

/** j = C Lᵀ (L C Lᵀ + λ I)⁺ d. λ = 0 gives the (prior-weighted) pseudo-inverse, which fits the data exactly. */
export function gaussSolve(p: GaussPrior, d: ArrayLike<number>, lambda: number): Float64Array {
  const M = d.length;
  const w = new Float64Array(M);
  for (let k = 0; k < p.rank; k++) {
    let c = 0;
    for (let i = 0; i < M; i++) c += p.vectors[i][k] * d[i];
    c /= p.values[k] + lambda;
    for (let i = 0; i < M; i++) w[i] += p.vectors[i][k] * c;
  }
  return Float64Array.from({ length: p.CLt.length }, (_, n) => {
    let s = 0;
    for (let i = 0; i < M; i++) s += p.CLt[n][i] * w[i];
    return s;
  });
}

/** Find the parameter (searched on a log scale between lo and hi) at which a residual that increases with it equals `target`. */
export function discrepancy(residualAt: (x: number) => number, target: number, lo: number, hi: number, iters = 40): number {
  let a = Math.log(lo);
  let b = Math.log(hi);
  if (residualAt(lo) >= target) return lo;
  if (residualAt(hi) <= target) return hi;
  for (let it = 0; it < iters; it++) {
    const m = (a + b) / 2;
    if (residualAt(Math.exp(m)) < target) a = m;
    else b = m;
  }
  return Math.exp((a + b) / 2);
}

/** Largest eigenvalue of Lᵀ L (power iteration on L Lᵀ). */
function lipschitz(L: Mat): number {
  const M = L.length;
  let v = new Float64Array(M).fill(1 / Math.sqrt(M));
  let lam = 0;
  for (let it = 0; it < 200; it++) {
    const LtV = new Float64Array(L[0].length);
    for (let i = 0; i < M; i++) for (let n = 0; n < LtV.length; n++) LtV[n] += L[i][n] * v[i];
    const w = apply(L, LtV);
    lam = norm(w);
    v = w.map((x) => x / lam);
  }
  return lam;
}

/** L1-penalized least squares, min ½‖d − L j‖² + α‖j‖₁, by FISTA (Beck & Teboulle, 2009). */
export function l1Solve(L: Mat, d: ArrayLike<number>, alpha: number, opts: { iters?: number; start?: Float64Array; lip?: number } = {}): Float64Array {
  const N = L[0].length;
  const M = L.length;
  const lip = opts.lip ?? lipschitz(L);
  const step = 1 / lip;
  let x = opts.start ? Float64Array.from(opts.start) : new Float64Array(N);
  let y = Float64Array.from(x);
  let t = 1;
  const iters = opts.iters ?? 1500;
  for (let it = 0; it < iters; it++) {
    const r = apply(L, y);
    for (let i = 0; i < M; i++) r[i] -= d[i];
    const xn = new Float64Array(N);
    for (let n = 0; n < N; n++) {
      let g = 0;
      for (let i = 0; i < M; i++) g += L[i][n] * r[i];
      const z = y[n] - step * g;
      const th = step * alpha;
      xn[n] = z > th ? z - th : z < -th ? z + th : 0;
    }
    const tn = (1 + Math.sqrt(1 + 4 * t * t)) / 2;
    const f = (t - 1) / tn;
    for (let n = 0; n < N; n++) y[n] = xn[n] + f * (xn[n] - x[n]);
    x = xn;
    t = tn;
  }
  return x;
}

export function maxAlpha(L: Mat, d: ArrayLike<number>): number {
  let m = 0;
  for (let n = 0; n < L[0].length; n++) {
    let g = 0;
    for (let i = 0; i < L.length; i++) g += L[i][n] * d[i];
    m = Math.max(m, Math.abs(g));
  }
  return m;
}

/** Solve a small least-squares problem min ‖d − A x‖ for the columns `cols` of L (normal equations). */
function lstsqCols(L: Mat, d: ArrayLike<number>, cols: number[]): { x: Float64Array; res: number } {
  const k = cols.length;
  const G: Mat = Array.from({ length: k }, () => new Float64Array(k));
  const b = new Float64Array(k);
  for (let a = 0; a < k; a++) {
    for (let c = a; c < k; c++) {
      let s = 0;
      for (let i = 0; i < L.length; i++) s += L[i][cols[a]] * L[i][cols[c]];
      G[a][c] = s;
      G[c][a] = s;
    }
    for (let i = 0; i < L.length; i++) b[a] += L[i][cols[a]] * d[i];
  }
  // Gaussian elimination (k ≤ 3)
  const A = G.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < k; c++) {
    let p = c;
    for (let r = c + 1; r < k; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    if (Math.abs(A[c][c]) < 1e-14) return { x: new Float64Array(k), res: Infinity };
    for (let r = 0; r < k; r++) {
      if (r === c) continue;
      const f = A[r][c] / A[c][c];
      for (let q = c; q <= k; q++) A[r][q] -= f * A[c][q];
    }
  }
  const x = Float64Array.from({ length: k }, (_, i) => A[i][k] / A[i][i]);
  let res = 0;
  for (let i = 0; i < L.length; i++) {
    let s = d[i];
    for (let a = 0; a < k; a++) s -= L[i][cols[a]] * x[a];
    res += s * s;
  }
  return { x, res: Math.sqrt(res) };
}

/**
 * Few-dipole fit: the best single source; if its residual exceeds `target`, the best pair; then the
 * best triple. Positions must be at least `minSep` sources apart. Exhaustive search.
 */
export function fewDipoles(L: Mat, d: ArrayLike<number>, target: number, maxK = 3, minSep = 2): { j: Float64Array; cols: number[]; res: number } {
  const N = L[0].length;
  let best: { cols: number[]; x: Float64Array<ArrayBufferLike>; res: number } = { cols: [], x: new Float64Array(0), res: norm(d) };
  for (let k = 1; k <= maxK; k++) {
    best = { cols: [], x: new Float64Array(0), res: Infinity };
    const visit = (cols: number[]) => {
      const r = lstsqCols(L, d, cols);
      if (r.res < best.res) best = { cols: [...cols], x: r.x, res: r.res };
    };
    if (k === 1) for (let a = 0; a < N; a++) visit([a]);
    if (k === 2) for (let a = 0; a < N; a++) for (let b = a + minSep; b < N; b++) visit([a, b]);
    if (k === 3)
      for (let a = 0; a < N; a++) for (let b = a + minSep; b < N; b++) for (let c = b + minSep; c < N; c++) visit([a, b, c]);
    if (best.res <= target) break;
  }
  const j = new Float64Array(N);
  best.cols.forEach((c, i) => (j[c] = best.x[i]));
  return { j, cols: best.cols, res: best.res };
}

/** Average-referenced Gaussian noise vector with unit RMS, from a seeded generator. */
export function unitNoise(m: number, gauss: () => number): Float64Array {
  const n = Float64Array.from({ length: m }, () => gauss());
  const mean = n.reduce((a, b) => a + b, 0) / m;
  for (let i = 0; i < m; i++) n[i] -= mean;
  const rms = norm(n) / Math.sqrt(m);
  return n.map((v) => v / rms);
}

/* ---------- A 2D slice of the brain, for the depth demo (LORETA, Pascual-Marqui et al., 1994) ---------- */

export interface Grid2D {
  /** Source positions (m) in the x-z plane. */
  x: Float64Array;
  z: Float64Array;
  /** Integer grid coordinates. */
  ix: Int32Array;
  iz: Int32Array;
  spacing: number;
}

/**
 * Sources on a square grid (spacing in m) in the vertical plane through the vertex, inside the brain
 * (radius ≤ rMax) and above z ≥ zMin, oriented radially (away from the centre of the head).
 */
export function grid2D(spacing = 0.005, rMax = 0.075, zMin = 0.005): Grid2D {
  const xs: number[] = [];
  const zs: number[] = [];
  const ixs: number[] = [];
  const izs: number[] = [];
  const n = Math.ceil(rMax / spacing);
  for (let iz = 0; iz <= n; iz++)
    for (let ix = -n; ix <= n; ix++) {
      const x = ix * spacing;
      const z = iz * spacing;
      if (z < zMin - 1e-9 || Math.hypot(x, z) > rMax + 1e-9) continue;
      xs.push(x);
      zs.push(z);
      ixs.push(ix);
      izs.push(iz);
    }
  return { x: Float64Array.from(xs), z: Float64Array.from(zs), ix: Int32Array.from(ixs), iz: Int32Array.from(izs), spacing };
}

/** Average-referenced leadfield of the grid's radial sources, M × N, µV per nA·m. */
export function gridLeadfield(g: Grid2D, nElec: number): Mat {
  const el: Vec3[] = electrodeDeg(nElec).map((d) => [SCALP_RADIUS * Math.sin(rad(d)), 0, SCALP_RADIUS * Math.cos(rad(d))]);
  const L: Mat = Array.from({ length: nElec }, () => new Float64Array(g.x.length));
  for (let j = 0; j < g.x.length; j++) {
    const r = Math.hypot(g.x[j], g.z[j]);
    const v = spherePotential([g.x[j], 0, g.z[j]], [(g.x[j] / r) * 1e-9, 0, (g.z[j] / r) * 1e-9], el, FOUR_SHELL);
    const mean = v.reduce((a, b) => a + b, 0) / nElec;
    for (let i = 0; i < nElec; i++) L[i][j] = (v[i] - mean) * 1e6;
  }
  return L;
}

/** Column norms ‖l_i‖ of a leadfield. */
export function columnNorms(L: Mat): Float64Array {
  const N = L[0].length;
  return Float64Array.from({ length: N }, (_, n) => {
    let s = 0;
    for (let i = 0; i < L.length; i++) s += L[i][n] * L[i][n];
    return Math.sqrt(s);
  });
}

/** Prior covariance of depth-weighted minimum norm: diag(‖l_i‖^(−2p)). */
export function depthCov(L: Mat, p = 1): Mat {
  const w = columnNorms(L);
  return Array.from({ length: w.length }, (_, i) => {
    const r = new Float64Array(w.length);
    r[i] = w[i] ** (-2 * p);
    return r;
  });
}

/**
 * Prior covariance of LORETA: C = W⁻¹ with W = Ω BᵀB Ω, Ω = diag(‖l_i‖) and B the discrete Laplacian
 * on the grid, (A − I) with A averaging the 4 grid neighbours (missing neighbours count as zero).
 */
export function loretaCov(L: Mat, g: Grid2D, invert: (A: Mat) => Mat): Mat {
  const N = g.x.length;
  const key = (ix: number, iz: number) => `${ix},${iz}`;
  const index = new Map<string, number>();
  for (let i = 0; i < N; i++) index.set(key(g.ix[i], g.iz[i]), i);
  const B: Mat = Array.from({ length: N }, () => new Float64Array(N));
  for (let i = 0; i < N; i++) {
    B[i][i] = -1;
    for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const k = index.get(key(g.ix[i] + dx, g.iz[i] + dz));
      if (k !== undefined) B[i][k] += 0.25;
    }
  }
  const BtB: Mat = Array.from({ length: N }, () => new Float64Array(N));
  for (let k = 0; k < N; k++) {
    const bk = B[k];
    for (let i = 0; i < N; i++) {
      if (bk[i] === 0) continue;
      for (let j = 0; j < N; j++) if (bk[j] !== 0) BtB[i][j] += bk[i] * bk[j];
    }
  }
  const Binv = invert(BtB);
  const w = columnNorms(L);
  return Binv.map((r, i) => r.map((v, j) => v / (w[i] * w[j])));
}
