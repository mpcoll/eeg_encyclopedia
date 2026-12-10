/**
 * Spherical-spline interpolation (Perrin et al., 1989) of electrode values onto the HeadMap grid,
 * for scalp maps of real data on the analysis/erp-components page. Same kernel and regularization as
 * MNE's bad-channel interpolation (_make_interpolation_matrix: stiffness 4, 50 Legendre terms, alpha 1e-5).
 */
import type { Vec3 } from '../../../lib/dsp/sphereEEG';

const M = 4;
const N_TERMS = 50;
const ALPHA = 1e-5;

/** Legendre polynomials P_1..P_N at x (P_0 omitted). */
function legendre(x: number, n: number): number[] {
  const out: number[] = [];
  let p0 = 1;
  let p1 = x;
  out.push(p1);
  for (let k = 2; k <= n; k++) {
    const p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
    out.push(p2);
    p0 = p1;
    p1 = p2;
  }
  return out;
}

function gFun(cosang: number): number {
  const x = Math.max(-1, Math.min(1, cosang));
  const p = legendre(x, N_TERMS);
  let s = 0;
  for (let n = 1; n <= N_TERMS; n++) s += ((2 * n + 1) / (n ** M * (n + 1) ** M)) * p[n - 1];
  return s / (4 * Math.PI);
}

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Solve A x = b (dense, Gaussian elimination with partial pivoting). */
function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const a = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[piv][c])) piv = r;
    [a[c], a[piv]] = [a[piv], a[c]];
    for (let r = c + 1; r < n; r++) {
      const f = a[r][c] / a[c][c];
      for (let k = c; k <= n; k++) a[r][k] -= f * a[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = a[r][n];
    for (let k = r + 1; k < n; k++) s -= a[r][k] * x[k];
    x[r] = s / a[r][r];
  }
  return x;
}

/**
 * Precompute an interpolation matrix from electrodes to grid points: values at the grid are
 * W · v (W has one row per grid point; null points give NaN rows).
 */
export function splineMatrix(electrodesIn: Vec3[], grid: (Vec3 | null)[]): (Float64Array | null)[] {
  const electrodes = electrodesIn.map((e) => {
    const r = Math.hypot(e[0], e[1], e[2]);
    return [e[0] / r, e[1] / r, e[2] / r] as Vec3;
  });
  const n = electrodes.length;
  // [G 1; 1ᵀ 0] [c; c0] = [v; 0]  →  c = Ainv[:, :n] v ; we need, per grid point, w = [g(x)ᵀ, 1] · Ainv[:, :n]
  const A: number[][] = [];
  for (let i = 0; i < n; i++) {
    const row = electrodes.map((e) => gFun(dot(electrodes[i], e)));
    row[i] += ALPHA;
    row.push(1);
    A.push(row);
  }
  A.push([...new Array(n).fill(1), 0]);
  // Columns of Ainv for the first n unit vectors.
  const inv: number[][] = [];
  for (let j = 0; j < n; j++) {
    const e = new Array(n + 1).fill(0);
    e[j] = 1;
    inv.push(solve(A, e)); // column j of Ainv
  }
  return grid.map((u) => {
    if (!u) return null;
    const r = Math.hypot(u[0], u[1], u[2]);
    const uu: Vec3 = [u[0] / r, u[1] / r, u[2] / r];
    const gx = electrodes.map((e) => gFun(dot(uu, e)));
    gx.push(1);
    const w = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let k = 0; k <= n; k++) s += gx[k] * inv[j][k];
      w[j] = s;
    }
    return w;
  });
}

/** Apply a precomputed interpolation matrix to electrode values. */
export function interpolate(W: (Float64Array | null)[], values: ArrayLike<number>): Float64Array {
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
