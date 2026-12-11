/**
 * Matrix rank of multichannel data, for the rank demo of preprocessing/referencing.
 *
 * The rank is the number of independent directions the channels vary in: the number of non-zero
 * singular values of the (channels × samples) data matrix. Rounding makes the "zero" ones tiny but not
 * exactly zero, so rank is counted above a tolerance; numpy.linalg.matrix_rank uses
 * s_max · max(m, n) · eps. To see the zero singular values at machine precision they must be computed
 * without squaring the data (an eigendecomposition of X Xᵀ puts them near √eps · s_max instead), so this
 * module uses a Householder QR of Xᵀ followed by a one-sided Jacobi SVD of the small R factor.
 */
import { gaussian, rng } from "./random";

export const EPS = 2 ** -52;

/** R factor (m × m, row-major, upper triangular) of the QR decomposition of Xᵀ, where X has the given
 * m rows of n samples (m ≤ n). With `center`, each row's mean is removed first. */
export function qrR(rows: ArrayLike<number>[], center = true): Float64Array {
  const m = rows.length;
  const n = rows[0].length;
  if (m > n) throw new Error("qrR: needs at least as many samples as channels");
  // columns of the tall matrix Xᵀ (n × m) = the channels
  const cols = rows.map((r) => {
    const c = Float64Array.from(r);
    if (center) {
      let mu = 0;
      for (let t = 0; t < n; t++) mu += c[t];
      mu /= n;
      for (let t = 0; t < n; t++) c[t] -= mu;
    }
    return c;
  });
  const R = new Float64Array(m * m);
  for (let k = 0; k < m; k++) {
    const a = cols[k];
    let norm = 0;
    for (let t = k; t < n; t++) norm += a[t] * a[t];
    norm = Math.sqrt(norm);
    if (norm === 0) continue;
    const alpha = a[k] > 0 ? -norm : norm;
    // v = a[k:] − alpha e1, stored in place; H = I − 2 v vᵀ / (vᵀ v)
    a[k] -= alpha;
    let vv = 0;
    for (let t = k; t < n; t++) vv += a[t] * a[t];
    for (let j = k + 1; j < m; j++) {
      const b = cols[j];
      let dot = 0;
      for (let t = k; t < n; t++) dot += a[t] * b[t];
      const f = (2 * dot) / vv;
      for (let t = k; t < n; t++) b[t] -= f * a[t];
    }
    R[k * m + k] = alpha;
    for (let j = k + 1; j < m; j++) R[k * m + j] = cols[j][k];
  }
  return R;
}

/** Singular values of a small square matrix (row-major, m × m), descending, by one-sided Jacobi
 * rotations on its columns: accurate to machine precision relative to the largest. */
export function jacobiSingularValues(
  A: ArrayLike<number>,
  m: number,
  maxSweeps = 60,
): Float64Array {
  // work on the columns
  const c = Array.from({ length: m }, (_, j) =>
    Float64Array.from({ length: m }, (_, i) => A[i * m + j]),
  );
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let rotated = false;
    for (let p = 0; p < m - 1; p++)
      for (let q = p + 1; q < m; q++) {
        const x = c[p];
        const y = c[q];
        let a = 0;
        let b = 0;
        let g = 0;
        for (let i = 0; i < m; i++) {
          a += x[i] * x[i];
          b += y[i] * y[i];
          g += x[i] * y[i];
        }
        if (g === 0 || Math.abs(g) <= EPS * Math.sqrt(a * b)) continue;
        rotated = true;
        const zeta = (b - a) / (2 * g);
        const t =
          Math.sign(zeta || 1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
        const cs = 1 / Math.sqrt(1 + t * t);
        const sn = cs * t;
        for (let i = 0; i < m; i++) {
          const xi = x[i];
          const yi = y[i];
          x[i] = cs * xi - sn * yi;
          y[i] = sn * xi + cs * yi;
        }
      }
    if (!rotated) break;
  }
  const s = c.map((col) => Math.sqrt(col.reduce((acc, v) => acc + v * v, 0)));
  return Float64Array.from(s.sort((u, v) => v - u));
}

/** Singular values of the (channels × samples) data, descending; rows centred by default. */
export function singularValues(
  rows: ArrayLike<number>[],
  center = true,
): Float64Array {
  return jacobiSingularValues(qrR(rows, center), rows.length);
}

/** numpy.linalg.matrix_rank's default tolerance for an m × n matrix with singular values s. */
export function numpyTol(s: ArrayLike<number>, m: number, n: number): number {
  return s[0] * Math.max(m, n) * EPS;
}

/** Number of singular values above the tolerance. */
export function rankOf(s: ArrayLike<number>, tol: number): number {
  let r = 0;
  for (let i = 0; i < s.length; i++) if (s[i] > tol) r++;
  return r;
}

/* ---------------- three simulated channels ---------------- */

export type CloudKind =
  "independent" | "average" | "interpolated" | "bridged" | "ica";
export const CLOUD_CHANNELS = ["Fz", "Cz", "Pz"] as const;
export const CLOUD_N = 400;
/** Relative size of the difference between the bridged channels (SD of the leak / SD of Fz). */
export const BRIDGE_LEAK = 0.02;
/** Mixing matrix of the three sources (columns) into Fz, Cz, Pz (rows). */
export const CLOUD_MIXING = [
  [1.0, 0.6, -0.3],
  [0.7, -0.2, 0.9],
  [0.4, -1.0, 0.5],
];
/** ICA case: the component that is removed (index into the mixing columns). */
export const ICA_REMOVED = 0;

export interface Cloud {
  /** x[c][t], three channels (Fz, Cz, Pz), µV. */
  x: Float64Array[];
  /** Singular values, descending (centred data). */
  s: Float64Array;
  /** Unit directions in channel space (Fz, Cz, Pz) of the three singular vectors, same order as s. */
  dirs: [number, number, number][];
}

/** Three simulated channels for each case (same sources, seed 3). */
export function simulateCloud(kind: CloudKind): Cloud {
  const g = gaussian(rng(3));
  const lap = rng(11);
  const n = CLOUD_N;
  // three independent sources: two Gaussian, one heavy-tailed (Laplace) so ICA could find it
  const S = [0, 1, 2].map((k) =>
    Float64Array.from({ length: n }, () => {
      if (k === 0) {
        const u = lap() - 0.5;
        return -Math.sign(u) * Math.log(1 - 2 * Math.abs(u)) * 7;
      }
      return g() * (k === 1 ? 7 : 5);
    }),
  );
  const mix = (cols: number[]) =>
    [0, 1, 2].map((c) => {
      const y = new Float64Array(n);
      for (const k of cols) {
        const w = CLOUD_MIXING[c][k];
        for (let t = 0; t < n; t++) y[t] += w * S[k][t];
      }
      return y;
    });
  let x = mix([0, 1, 2]);
  if (kind === "average") {
    const avg = new Float64Array(n);
    for (const c of x) for (let t = 0; t < n; t++) avg[t] += c[t] / 3;
    x = x.map((c) => c.map((v, t) => v - avg[t]));
  } else if (kind === "interpolated") {
    x[1] = x[0].map((v, t) => 0.5 * v + 0.5 * x[2][t]);
  } else if (kind === "bridged") {
    let sd = 0;
    for (const v of x[0]) sd += v * v;
    sd = Math.sqrt(sd / n);
    const gl = gaussian(rng(23));
    x[1] = x[0].map((v) => v + BRIDGE_LEAK * sd * gl());
  } else if (kind === "ica") {
    x = mix([0, 1, 2].filter((k) => k !== ICA_REMOVED));
  }
  const s = singularValues(x);
  return { x, s, dirs: principalDirections(x) };
}

/** Unit directions (in channel space) of the principal axes of a 3-channel cloud, by Jacobi
 * eigendecomposition of the 3 × 3 covariance; descending variance. */
export function principalDirections(
  x: ArrayLike<number>[],
): [number, number, number][] {
  const n = x[0].length;
  const mu = x.map((c) => {
    let m = 0;
    for (let t = 0; t < n; t++) m += c[t];
    return m / n;
  });
  const C = [0, 1, 2].map((i) =>
    [0, 1, 2].map((j) => {
      let acc = 0;
      for (let t = 0; t < n; t++) acc += (x[i][t] - mu[i]) * (x[j][t] - mu[j]);
      return acc / n;
    }),
  );
  const V = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let sweep = 0; sweep < 50; sweep++) {
    let off = 0;
    for (let p = 0; p < 2; p++)
      for (let q = p + 1; q < 3; q++) off += C[p][q] ** 2;
    if (off < 1e-30) break;
    for (let p = 0; p < 2; p++)
      for (let q = p + 1; q < 3; q++) {
        if (Math.abs(C[p][q]) < 1e-300) continue;
        const theta = (C[q][q] - C[p][p]) / (2 * C[p][q]);
        const t =
          Math.sign(theta || 1) /
          (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < 3; k++) {
          const ckp = C[k][p];
          const ckq = C[k][q];
          C[k][p] = c * ckp - s * ckq;
          C[k][q] = s * ckp + c * ckq;
        }
        for (let k = 0; k < 3; k++) {
          const cpk = C[p][k];
          const cqk = C[q][k];
          C[p][k] = c * cpk - s * cqk;
          C[q][k] = s * cpk + c * cqk;
        }
        for (let k = 0; k < 3; k++) {
          const vkp = V[k][p];
          const vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
  }
  const order = [0, 1, 2].sort((a, b) => C[b][b] - C[a][a]);
  return order.map(
    (k) => [V[0][k], V[1][k], V[2][k]] as [number, number, number],
  );
}
