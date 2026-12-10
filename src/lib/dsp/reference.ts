/**
 * EEG re-referencing as linear transforms of the channel data, computed as MNE-Python does:
 * - a new reference (one channel, or the mean of several, e.g. linked mastoids or the average);
 * - the spherical-spline surface Laplacian / current source density (Perrin et al., 1989), ported from
 *   mne.preprocessing.compute_current_source_density;
 * - REST (Yao, 2001), ported from mne.set_eeg_reference(..., ref_channels="REST", forward=...).
 * Every function returns an n × n matrix M (rows = output channels) so that new = M · old, for one
 * time point or a whole recording. Tested against MNE in __tests__/reference.test.ts.
 */
import type { Vec3 } from './sphereEEG';

export type Matrix = Float64Array[];

export function identity(n: number): Matrix {
  return Array.from({ length: n }, (_, i) => {
    const r = new Float64Array(n);
    r[i] = 1;
    return r;
  });
}

/** new_i = old_i − mean(old[refIdx]) for every channel (the reference channels included). */
export function referenceMatrix(n: number, refIdx: number[]): Matrix {
  const M = identity(n);
  if (refIdx.length === 0) return M;
  const w = 1 / refIdx.length;
  for (let i = 0; i < n; i++) for (const j of refIdx) M[i][j] -= w;
  return M;
}

/** Average reference over all n channels. */
export function averageMatrix(n: number): Matrix {
  return referenceMatrix(n, Array.from({ length: n }, (_, i) => i));
}

/** M · x for one vector of channel values. */
export function applyVec(M: Matrix, x: ArrayLike<number>): Float64Array {
  const out = new Float64Array(M.length);
  for (let i = 0; i < M.length; i++) {
    const r = M[i];
    let s = 0;
    for (let j = 0; j < r.length; j++) s += r[j] * x[j];
    out[i] = s;
  }
  return out;
}

/** M · X for channel × time data. */
export function applyData(M: Matrix, X: ArrayLike<number>[]): Float64Array[] {
  const nT = X[0]?.length ?? 0;
  return M.map((r) => {
    const out = new Float64Array(nT);
    for (let j = 0; j < r.length; j++) {
      const w = r[j];
      if (w === 0) continue;
      const xj = X[j];
      for (let t = 0; t < nT; t++) out[t] += w * xj[t];
    }
    return out;
  });
}

export function matMul(A: Matrix, B: Matrix): Matrix {
  const n = A.length;
  const m = B[0].length;
  const k = B.length;
  return Array.from({ length: n }, (_, i) => {
    const r = new Float64Array(m);
    for (let p = 0; p < k; p++) {
      const a = A[i][p];
      if (a === 0) continue;
      const bp = B[p];
      for (let j = 0; j < m; j++) r[j] += a * bp[j];
    }
    return r;
  });
}

/* ---------------- Spherical-spline surface Laplacian (CSD) ---------------- */

/** Σ_{n=1..N} c_n P_n(x) (Legendre series without the P_0 term), as numpy.polynomial.legendre.legval. */
function legSeries(x: number, coef: number[]): number {
  let p0 = 1;
  let p1 = x;
  let s = coef[0] * p1;
  for (let n = 2; n <= coef.length; n++) {
    const p2 = ((2 * n - 1) * x * p1 - (n - 1) * p0) / n;
    s += coef[n - 1] * p2;
    p0 = p1;
    p1 = p2;
  }
  return s;
}

/** Gauss–Jordan inverse of a dense square matrix (partial pivoting). */
export function invert(A: number[][]): number[][] {
  const n = A.length;
  const a = A.map((r, i) => {
    const row = new Array(2 * n).fill(0);
    for (let j = 0; j < n; j++) row[j] = r[j];
    row[n + i] = 1;
    return row;
  });
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[piv][c])) piv = r;
    [a[c], a[piv]] = [a[piv], a[c]];
    const d = a[c][c];
    for (let k = 0; k < 2 * n; k++) a[c][k] /= d;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = a[r][c];
      if (f === 0) continue;
      for (let k = 0; k < 2 * n; k++) a[r][k] -= f * a[c][k];
    }
  }
  return a.map((r) => r.slice(n));
}

export interface CsdOptions {
  /** Head radius in m (MNE fits it to the digitization; 0.095 m for a standard montage). */
  radius?: number;
  lambda2?: number;
  stiffness?: number;
  nLegendre?: number;
}

/**
 * CSD transform for electrodes at directions u (unit vectors from the sphere centre). Output units:
 * input units per m² (V → V/m², µV → µV/m²). Same algorithm and defaults as MNE.
 */
export function csdMatrix(uIn: Vec3[], opts: CsdOptions = {}): Matrix {
  const { radius = 0.095, lambda2 = 1e-5, stiffness = 4, nLegendre = 50 } = opts;
  const n = uIn.length;
  const u = uIn.map((e) => {
    const r = Math.hypot(e[0], e[1], e[2]);
    return [e[0] / r, e[1] / r, e[2] / r] as Vec3;
  });
  const gC: number[] = [];
  const hC: number[] = [];
  for (let k = 1; k <= nLegendre; k++) {
    gC.push((2 * k + 1) / (k ** stiffness * (k + 1) ** stiffness * 4 * Math.PI));
    hC.push((2 * k + 1) / (k ** (stiffness - 1) * (k + 1) ** (stiffness - 1) * 4 * Math.PI));
  }
  const G: number[][] = [];
  const H: number[][] = [];
  for (let i = 0; i < n; i++) {
    G.push([]);
    H.push([]);
    for (let j = 0; j < n; j++) {
      const c = Math.max(-1, Math.min(1, u[i][0] * u[j][0] + u[i][1] * u[j][1] + u[i][2] * u[j][2]));
      G[i].push(legSeries(c, gC) + (i === j ? lambda2 : 0));
      H[i].push(legSeries(c, hC));
    }
  }
  const Gi = invert(G);
  const TC = new Array(n).fill(0); // column sums of Gi
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) TC[j] += Gi[i][j];
  const sgi = TC.reduce((a, b) => a + b, 0);
  // Z = I − 1/n (average reference of the identity); Cp2 = Gi · Z
  const Cp2: number[][] = Gi.map((row) => {
    const m = row.reduce((a, b) => a + b, 0) / n;
    return row.map((v) => v - m);
  });
  const c02 = new Array(n).fill(0);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) c02[j] += Cp2[i][j] / sgi;
  const C2 = Cp2.map((row, i) => row.map((v, j) => v - TC[i] * c02[j]));
  // X = (C2ᵀ · H)ᵀ / r² = Hᵀ · C2 / r²  (H is symmetric)
  const r2 = radius * radius;
  return Array.from({ length: n }, (_, i) => {
    const out = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += H[k][i] * C2[k][j];
      out[j] = s / r2;
    }
    return out;
  });
}

/* ---------------- REST ---------------- */

/** Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations: A = V diag(w) Vᵀ. */
export function eigSym(Ain: number[][]): { w: number[]; V: number[][] } {
  const n = Ain.length;
  const A = Ain.map((r) => r.slice());
  const V: number[][] = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    let diag = 0;
    for (let i = 0; i < n; i++) {
      diag += A[i][i] * A[i][i];
      for (let j = i + 1; j < n; j++) off += A[i][j] * A[i][j];
    }
    if (off <= 1e-30 * diag) break;
    for (let p = 0; p < n - 1; p++)
      for (let q = p + 1; q < n; q++) {
        const apq = A[p][q];
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k][p];
          const akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k];
          const aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p];
          const vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
  }
  return { w: A.map((r, i) => r[i]), V };
}

/**
 * REST transform from a lead field G (rows = the n channels, columns = source components), as MNE:
 * the data are average-referenced (Va), the potentials at infinity are estimated as Vp = G · pinv(Ga) · Va
 * with Ga the average-referenced lead field (pinv with rtol 1e-6), and the mean of Vp is added back to Va.
 */
export function restMatrix(G: ArrayLike<number>[]): Matrix {
  const n = G.length;
  const m = G[0].length;
  const colMean = new Float64Array(m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) colMean[j] += G[i][j] / n;
  const Ga = G.map((r) => Float64Array.from({ length: m }, (_, j) => r[j] - colMean[j]));
  // pinv(Ga) = Gaᵀ (Ga Gaᵀ)⁺ ; singular values s = √eig, keep s > 1e-6 · s_max (λ > 1e-12 · λ_max)
  const K: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  const GGa: number[][] = Array.from({ length: n }, () => new Array(n).fill(0)); // G Gaᵀ
  for (let i = 0; i < n; i++)
    for (let k = 0; k < n; k++) {
      let s = 0;
      let s2 = 0;
      for (let j = 0; j < m; j++) {
        s += Ga[i][j] * Ga[k][j];
        s2 += G[i][j] * Ga[k][j];
      }
      K[i][k] = s;
      GGa[i][k] = s2;
    }
  const { w, V } = eigSym(K);
  const wMax = Math.max(...w);
  const Kp: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let e = 0; e < n; e++) {
    if (!(w[e] > 1e-12 * wMax)) continue;
    const inv = 1 / w[e];
    for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) Kp[i][k] += V[i][e] * V[k][e] * inv;
  }
  // R = G Ga⁺ = (G Gaᵀ) Kp
  const R: number[][] = GGa.map((row) => {
    const out = new Array(n).fill(0);
    for (let k = 0; k < n; k++) {
      const a = row[k];
      for (let j = 0; j < n; j++) out[j] += a * Kp[k][j];
    }
    return out;
  });
  // M = H + 1 · mean_rows(R) · H, with H = I − 11ᵀ/n
  const rbar = new Array(n).fill(0);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) rbar[j] += R[i][j] / n;
  const rbarMean = rbar.reduce((a, b) => a + b, 0) / n;
  const rowH = rbar.map((v) => v - rbarMean); // mean_rows(R) · H
  const Hm = averageMatrix(n);
  return Hm.map((r) => Float64Array.from(r, (v, j) => v + rowH[j]));
}
