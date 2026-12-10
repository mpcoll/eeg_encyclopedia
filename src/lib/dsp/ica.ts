/**
 * Small linear-algebra and ICA toolkit for the preprocessing/ica page.
 *
 * - `whiten`: centre the channels and rotate/scale them so they are uncorrelated with unit variance
 *   (PCA whitening, as in scikit-learn's FastICA and MNE's ICA before the ICA step).
 * - `fastica`: symmetric (parallel) FastICA with the logcosh contrast (Hyvärinen, 1999), the
 *   algorithm of sklearn.decomposition.FastICA(algorithm='parallel', fun='logcosh').
 * - `pca`: principal components, for comparison.
 *
 * Channels are rows: X[c][t]. Matrices are arrays of Float64Array rows. Meant for a handful of
 * channels (≤ 32); tested against scikit-learn in __tests__/ica.test.ts.
 */
import { rng, gaussian } from './random';

export type Mat = Float64Array[];

export function zeros(r: number, c: number): Mat {
  return Array.from({ length: r }, () => new Float64Array(c));
}

export function matMul(A: Mat, B: Mat): Mat {
  const r = A.length;
  const k = B.length;
  const c = B[0].length;
  const out = zeros(r, c);
  for (let i = 0; i < r; i++) {
    const oi = out[i];
    const ai = A[i];
    for (let j = 0; j < k; j++) {
      const a = ai[j];
      if (a === 0) continue;
      const bj = B[j];
      for (let t = 0; t < c; t++) oi[t] += a * bj[t];
    }
  }
  return out;
}

export function transpose(A: Mat): Mat {
  const out = zeros(A[0].length, A.length);
  for (let i = 0; i < A.length; i++) for (let j = 0; j < A[0].length; j++) out[j][i] = A[i][j];
  return out;
}

/** Eigen-decomposition of a symmetric matrix (cyclic Jacobi). Eigenvalues sorted in decreasing order; vectors are the columns of `vectors`. */
export function eigSym(S: Mat): { values: Float64Array; vectors: Mat } {
  const n = S.length;
  const a = S.map((r) => Float64Array.from(r));
  const v = zeros(n, n);
  for (let i = 0; i < n; i++) v[i][i] = 1;
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-30) break;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k][p];
          const akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p][k];
          const aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k][p];
          const vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => a[j][j] - a[i][i]);
  const values = Float64Array.from(order, (i) => a[i][i]);
  const vectors = zeros(n, n);
  for (let r = 0; r < n; r++) for (let k = 0; k < n; k++) vectors[r][k] = v[r][order[k]];
  return { values, vectors };
}

/** Inverse of a small square matrix (Gauss–Jordan with partial pivoting). */
export function inv(A: Mat): Mat {
  const n = A.length;
  const m = A.map((r, i) => {
    const row = new Float64Array(2 * n);
    row.set(r);
    row[n + i] = 1;
    return row;
  });
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(m[r][col]) > Math.abs(m[piv][col])) piv = r;
    [m[col], m[piv]] = [m[piv], m[col]];
    const d = m[col][col];
    if (Math.abs(d) < 1e-300) throw new Error('singular matrix');
    for (let k = 0; k < 2 * n; k++) m[col][k] /= d;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = m[r][col];
      if (f === 0) continue;
      for (let k = 0; k < 2 * n; k++) m[r][k] -= f * m[col][k];
    }
  }
  return m.map((r) => r.slice(n));
}

export function channelMeans(X: Mat): Float64Array {
  return Float64Array.from(X, (r) => r.reduce((s, v) => s + v, 0) / r.length);
}

export function covariance(X: Mat, mean = channelMeans(X)): Mat {
  const n = X.length;
  const T = X[0].length;
  const C = zeros(n, n);
  for (let i = 0; i < n; i++)
    for (let j = i; j < n; j++) {
      let s = 0;
      const xi = X[i];
      const xj = X[j];
      const mi = mean[i];
      const mj = mean[j];
      for (let t = 0; t < T; t++) s += (xi[t] - mi) * (xj[t] - mj);
      C[i][j] = C[j][i] = s / T;
    }
  return C;
}

/** Principal components: eigenvectors of the covariance (columns), with the variance each explains. */
export function pca(X: Mat): { components: Mat; variances: Float64Array; mean: Float64Array } {
  const mean = channelMeans(X);
  const { values, vectors } = eigSym(covariance(X, mean));
  return { components: vectors, variances: values, mean };
}

/**
 * PCA whitening: K = D^(-1/2) E^T keeps the first `nComp` components, so that K (X - mean) has an
 * identity covariance. Components with near-zero variance (rank deficiency) must be dropped by the caller.
 */
export function whiten(X: Mat, nComp = X.length): { K: Mat; mean: Float64Array; Z: Mat; variances: Float64Array } {
  const { components, variances, mean } = pca(X);
  const K = zeros(nComp, X.length);
  for (let k = 0; k < nComp; k++) {
    const s = 1 / Math.sqrt(Math.max(variances[k], 1e-300));
    for (let c = 0; c < X.length; c++) K[k][c] = components[c][k] * s;
  }
  const Xc = X.map((r, i) => r.map((v) => v - mean[i]));
  return { K, mean, Z: matMul(K, Xc), variances };
}

/** (W Wᵀ)^(-1/2) W: makes the rows of W orthonormal (symmetric decorrelation). */
function symDecorrelate(W: Mat): Mat {
  const { values, vectors } = eigSym(matMul(W, transpose(W)));
  const n = W.length;
  const S = zeros(n, n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += (vectors[i][k] * vectors[j][k]) / Math.sqrt(Math.max(values[k], 1e-300));
      S[i][j] = s;
    }
  return matMul(S, W);
}

export interface IcaResult {
  /** Unmixing matrix in channel space: sources = unmixing · (X − mean). */
  unmixing: Mat;
  /** Mixing matrix: columns are the scalp patterns of the components (X − mean ≈ mixing · sources). */
  mixing: Mat;
  mean: Float64Array;
  sources: Mat;
  /** Rotation found in the whitened space. */
  W: Mat;
  K: Mat;
  iterations: number;
  converged: boolean;
}

/**
 * Symmetric FastICA with the logcosh contrast (g = tanh). `wInit` (nComp × nComp) can be given to
 * reproduce another implementation; otherwise a seeded Gaussian matrix is used.
 */
export function fastica(X: Mat, opts: { nComp?: number; maxIter?: number; tol?: number; seed?: number; wInit?: Mat } = {}): IcaResult {
  const nComp = opts.nComp ?? X.length;
  const { maxIter = 400, tol = 1e-6, seed = 1 } = opts;
  const { K, mean, Z } = whiten(X, nComp);
  const T = Z[0].length;
  let W: Mat;
  if (opts.wInit) W = opts.wInit.map((r) => Float64Array.from(r));
  else {
    const g = gaussian(rng(seed));
    W = Array.from({ length: nComp }, () => Float64Array.from({ length: nComp }, () => g()));
  }
  W = symDecorrelate(W);
  let it = 0;
  let converged = false;
  for (; it < maxIter; it++) {
    const Y = matMul(W, Z);
    const Wn = zeros(nComp, nComp);
    for (let i = 0; i < nComp; i++) {
      const yi = Y[i];
      let gp = 0;
      const row = Wn[i];
      for (let t = 0; t < T; t++) {
        const g = Math.tanh(yi[t]);
        gp += 1 - g * g;
        for (let j = 0; j < nComp; j++) row[j] += g * Z[j][t];
      }
      gp /= T;
      for (let j = 0; j < nComp; j++) row[j] = row[j] / T - gp * W[i][j];
    }
    const W1 = symDecorrelate(Wn);
    // Convergence: rows of W1 and W parallel (|<w1_i, w_i>| → 1), as in scikit-learn.
    let lim = 0;
    for (let i = 0; i < nComp; i++) {
      let d = 0;
      for (let j = 0; j < nComp; j++) d += W1[i][j] * W[i][j];
      lim = Math.max(lim, Math.abs(Math.abs(d) - 1));
    }
    W = W1;
    if (lim < tol) {
      converged = true;
      it++;
      break;
    }
  }
  const unmixing = matMul(W, K);
  const Xc = X.map((r, i) => r.map((v) => v - mean[i]));
  const sources = matMul(unmixing, Xc);
  // Mixing = pseudo-inverse of the unmixing matrix: K⁺ Wᵀ (W orthonormal, K⁺ = E D^(1/2)).
  const mixing = nComp === X.length ? inv(unmixing) : pinvRows(unmixing);
  return { unmixing, mixing, mean, sources, W, K, iterations: it, converged };
}

/** Pseudo-inverse of a full-row-rank wide matrix: Aᵀ (A Aᵀ)⁻¹. */
export function pinvRows(A: Mat): Mat {
  const At = transpose(A);
  return matMul(At, inv(matMul(A, At)));
}

/** Excess kurtosis (0 for a Gaussian; large and positive for sparse, spiky signals such as blinks). */
export function kurtosis(x: ArrayLike<number>): number {
  const n = x.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += x[i];
  m /= n;
  let m2 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = (x[i] - m) ** 2;
    m2 += d;
    m4 += d * d;
  }
  m2 /= n;
  m4 /= n;
  return m4 / (m2 * m2) - 3;
}

export function correlation(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = a.length;
  let ma = 0;
  let mb = 0;
  for (let i = 0; i < n; i++) {
    ma += a[i];
    mb += b[i];
  }
  ma /= n;
  mb /= n;
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - ma;
    const db = b[i] - mb;
    sab += da * db;
    saa += da * da;
    sbb += db * db;
  }
  return sab / Math.sqrt(saa * sbb || 1);
}

/**
 * Remove components and project back to the channels: X_clean = X − mixing[:, drop] · sources[drop].
 * Same operation as mne.preprocessing.ICA.apply with `exclude`.
 */
export function removeComponents(X: Mat, mixing: Mat, sources: Mat, drop: number[]): Mat {
  return X.map((row, c) => {
    const out = Float64Array.from(row);
    for (const k of drop) {
      const a = mixing[c][k];
      const s = sources[k];
      for (let t = 0; t < out.length; t++) out[t] -= a * s[t];
    }
    return out;
  });
}

/** Sources of a fitted decomposition: S = unmixing · (X − mean) (rows: components). */
export function applyUnmixing(unmixing: ArrayLike<number>[], mean: ArrayLike<number>, X: Mat): Mat {
  const T = X[0].length;
  return Array.from(unmixing, (w) => {
    const s = new Float64Array(T);
    for (let c = 0; c < X.length; c++) {
      const wc = w[c];
      if (wc === 0) continue;
      const x = X[c];
      const m = mean[c];
      for (let t = 0; t < T; t++) s[t] += wc * (x[t] - m);
    }
    return s;
  });
}
