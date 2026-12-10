/**
 * Noise-covariance estimation as in MNE-Python 1.13 (mne.compute_covariance), for average-referenced
 * EEG. Tested against MNE in __tests__/noiseCov.test.ts.
 *
 * MNE's procedure, reproduced here:
 *  1. Stack the samples of all epochs (epoch by epoch, time within epoch): X is n × p.
 *  2. Project onto the rank-r subspace of the data (r = p − 1 after an average reference). Every
 *     estimator used here is rotation-invariant, so any orthonormal basis of that subspace gives the
 *     same result; we use the Helmert basis.
 *  3. Estimate an r × r covariance with the data assumed centred (MNE passes assume_centered=True):
 *       empirical    S = YᵀY / n
 *       ledoit_wolf  (1 − α) S + α μ I, α from the Ledoit–Wolf formula (scikit-learn's), μ = tr(S)/r
 *       shrunk       the same, with α chosen from 30 values (logspace(−4, 0)) by 3-fold
 *                    cross-validated Gaussian log-likelihood (contiguous folds, as scikit-learn's KFold)
 *  4. Map back to p × p and multiply by n / (n − 1).
 */
import { cholesky, eigSym } from './linalg';

export type CovMethod = 'empirical' | 'ledoit_wolf' | 'shrunk';

export interface CovEstimate {
  method: CovMethod;
  /** p × p, row-major, in the data's units squared. */
  C: Float64Array;
  p: number;
  nSamples: number;
  /** Fraction of the scaled identity mixed in (null for empirical). */
  shrinkage: number | null;
  /** shrunk only: the mean held-out log-likelihood of every candidate shrinkage. */
  cv?: { alpha: number; score: number }[];
}

/** p × (p − 1) orthonormal basis of the vectors with zero sum (Helmert contrasts), row-major. */
export function avgRefBasis(p: number): Float64Array {
  const r = p - 1;
  const B = new Float64Array(p * r);
  for (let k = 1; k <= r; k++) {
    const f = 1 / Math.sqrt(k * (k + 1));
    for (let i = 0; i < k; i++) B[i * r + (k - 1)] = f;
    B[k * r + (k - 1)] = -k * f;
  }
  return B;
}

/** Stack epochs[e][c][t] (only `which` epochs, default all) into samples × channels (n × p). */
export function stackEpochs(epochs: ArrayLike<number>[][], which?: ArrayLike<number>): { X: Float64Array; n: number; p: number } {
  const idx = which ? Array.from(which) : epochs.map((_, i) => i);
  const p = epochs[0].length;
  const nt = epochs[0][0].length;
  const n = idx.length * nt;
  const X = new Float64Array(n * p);
  let row = 0;
  for (const e of idx) {
    const ep = epochs[e];
    for (let t = 0; t < nt; t++, row++) for (let c = 0; c < p; c++) X[row * p + c] = ep[c][t];
  }
  return { X, n, p };
}

/** Y = X B (n × r): coordinates of each sample in the zero-sum subspace. */
export function toSubspace(X: ArrayLike<number>, n: number, p: number, B: ArrayLike<number>, r: number): Float64Array {
  const Y = new Float64Array(n * r);
  for (let s = 0; s < n; s++)
    for (let c = 0; c < p; c++) {
      const x = X[s * p + c];
      if (x === 0) continue;
      for (let k = 0; k < r; k++) Y[s * r + k] += x * B[c * r + k];
    }
  return Y;
}

/** (1/m) YᵀY over rows [from, to) of Y (n × r). */
function scatter(Y: ArrayLike<number>, r: number, from: number, to: number): Float64Array {
  const S = new Float64Array(r * r);
  for (let s = from; s < to; s++) {
    const o = s * r;
    for (let a = 0; a < r; a++) {
      const ya = Y[o + a];
      if (ya === 0) continue;
      for (let b = a; b < r; b++) S[a * r + b] += ya * Y[o + b];
    }
  }
  const m = Math.max(to - from, 1);
  for (let a = 0; a < r; a++)
    for (let b = a; b < r; b++) {
      S[a * r + b] /= m;
      S[b * r + a] = S[a * r + b];
    }
  return S;
}

function trace(S: ArrayLike<number>, r: number): number {
  let t = 0;
  for (let a = 0; a < r; a++) t += S[a * r + a];
  return t;
}

function shrink(S: ArrayLike<number>, r: number, alpha: number): Float64Array {
  const mu = trace(S, r) / r;
  const out = new Float64Array(r * r);
  for (let i = 0; i < r * r; i++) out[i] = (1 - alpha) * S[i];
  for (let a = 0; a < r; a++) out[a * r + a] += alpha * mu;
  return out;
}

/** scikit-learn's ledoit_wolf_shrinkage(Y, assume_centered=True). */
export function ledoitWolfShrinkage(Y: ArrayLike<number>, n: number, r: number): number {
  const S = scatter(Y, r, 0, n); // YᵀY / n
  const traceS = trace(S, r);
  const mu = traceS / r;
  let beta_ = 0; // Σ_s ‖y_s‖⁴
  for (let s = 0; s < n; s++) {
    let q = 0;
    for (let k = 0; k < r; k++) q += Y[s * r + k] ** 2;
    beta_ += q * q;
  }
  let delta_ = 0; // ‖YᵀY‖_F² / n²  = ‖S‖_F²
  for (let i = 0; i < r * r; i++) delta_ += S[i] * S[i];
  let beta = (1 / (r * n)) * (beta_ / n - delta_);
  let delta = delta_ - 2 * mu * traceS + r * mu * mu;
  delta /= r;
  beta = Math.min(beta, delta);
  return beta === 0 ? 0 : beta / delta;
}

/** Mean Gaussian log-likelihood per sample of test scatter T under covariance with eigen-decomposition
 * (λ, V): −½ (tr(T Σ⁻¹) + log det Σ + r log 2π)   (scikit-learn's log_likelihood). */
function loglikFromEig(d: ArrayLike<number>, sig: ArrayLike<number>, r: number): number {
  let tr = 0;
  let logdet = 0;
  for (let k = 0; k < r; k++) {
    tr += d[k] / sig[k];
    logdet += Math.log(sig[k]);
  }
  return -0.5 * (tr + logdet + r * Math.log(2 * Math.PI));
}

export const SHRUNK_GRID: number[] = Array.from({ length: 30 }, (_, i) => 10 ** (-4 + (4 * i) / 29));

/** Contiguous k-fold boundaries as scikit-learn's KFold(n_splits=k) (first n % k folds one larger). */
export function kfoldBounds(n: number, k = 3): [number, number][] {
  const out: [number, number][] = [];
  let start = 0;
  for (let f = 0; f < k; f++) {
    const size = Math.floor(n / k) + (f < n % k ? 1 : 0);
    out.push([start, start + size]);
    start += size;
  }
  return out;
}

function cvShrinkage(Y: Float64Array, n: number, r: number, grid: number[], folds: number) {
  const scores = new Float64Array(grid.length);
  const full = scatter(Y, r, 0, n);
  for (const [a, b] of kfoldBounds(n, folds)) {
    const T = scatter(Y, r, a, b);
    // training scatter = (n·S − m·T) / (n − m)
    const m = b - a;
    const S = new Float64Array(r * r);
    for (let i = 0; i < r * r; i++) S[i] = (n * full[i] - m * T[i]) / (n - m);
    const { values, vectors: V } = eigSym(S, r);
    // d_k = v_kᵀ T v_k
    const d = new Float64Array(r);
    for (let k = 0; k < r; k++) {
      let acc = 0;
      for (let i = 0; i < r; i++) {
        let ti = 0;
        for (let j = 0; j < r; j++) ti += T[i * r + j] * V[j * r + k];
        acc += V[i * r + k] * ti;
      }
      d[k] = acc;
    }
    const mu = trace(S, r) / r;
    grid.forEach((alpha, gi) => {
      const sig = Array.from(values, (l) => (1 - alpha) * Math.max(l, 0) + alpha * mu);
      scores[gi] += (sig.every((s) => s > 0) ? loglikFromEig(d, sig, r) : -Infinity) / folds;
    });
  }
  let best = 0;
  for (let i = 1; i < grid.length; i++) if (scores[i] > scores[best]) best = i;
  return { alpha: grid[best], cv: grid.map((alpha, i) => ({ alpha, score: scores[i] })) };
}

/**
 * Estimate the noise covariance of average-referenced samples X (n × p, rows = samples) with one of
 * MNE's methods. Returns a p × p matrix of rank p − 1 (zero along the average-reference direction).
 */
export function estimateCov(X: ArrayLike<number>, n: number, p: number, method: CovMethod, opts: { grid?: number[]; folds?: number } = {}): CovEstimate {
  const r = p - 1;
  const B = avgRefBasis(p);
  const Y = toSubspace(X, n, p, B, r);
  let Cr: Float64Array;
  let shrinkage: number | null = null;
  let cv: CovEstimate['cv'];
  const S = scatter(Y, r, 0, n);
  if (method === 'empirical') Cr = S;
  else if (method === 'ledoit_wolf') {
    shrinkage = ledoitWolfShrinkage(Y, n, r);
    Cr = shrink(S, r, shrinkage);
  } else {
    const res = cvShrinkage(Y, n, r, opts.grid ?? SHRUNK_GRID, opts.folds ?? 3);
    shrinkage = res.alpha;
    cv = res.cv;
    Cr = shrink(S, r, shrinkage);
  }
  // back to channels: C = B Cr Bᵀ · n/(n − 1)
  const f = n / Math.max(n - 1, 1);
  const BC = new Float64Array(p * r);
  for (let i = 0; i < p; i++)
    for (let k = 0; k < r; k++) {
      let s = 0;
      for (let l = 0; l < r; l++) s += B[i * r + l] * Cr[l * r + k];
      BC[i * r + k] = s;
    }
  const C = new Float64Array(p * p);
  for (let i = 0; i < p; i++)
    for (let j = i; j < p; j++) {
      let s = 0;
      for (let k = 0; k < r; k++) s += BC[i * r + k] * B[j * r + k];
      C[i * p + j] = C[j * p + i] = s * f;
    }
  return { method, C, p, nSamples: n, shrinkage, cv };
}

/**
 * How well a covariance whitens new data. Projects C and the test samples onto the zero-sum subspace,
 * whitens with the eigen-decomposition of C, and returns, for each whitened direction (ordered by
 * decreasing eigenvalue of C), the variance of the test samples along it (ideal: 1), plus the mean
 * Gaussian log-likelihood per sample of the test data.
 */
export function whiteningCheck(C: ArrayLike<number>, p: number, Xtest: ArrayLike<number>, nTest: number): { variance: Float64Array; eig: Float64Array; loglik: number } {
  const r = p - 1;
  const B = avgRefBasis(p);
  // Cr = Bᵀ C B
  const CB = new Float64Array(p * r);
  for (let i = 0; i < p; i++)
    for (let k = 0; k < r; k++) {
      let s = 0;
      for (let j = 0; j < p; j++) s += C[i * p + j] * B[j * r + k];
      CB[i * r + k] = s;
    }
  const Cr = new Float64Array(r * r);
  for (let a = 0; a < r; a++)
    for (let b = 0; b < r; b++) {
      let s = 0;
      for (let i = 0; i < p; i++) s += B[i * r + a] * CB[i * r + b];
      Cr[a * r + b] = s;
    }
  const { values, vectors: V } = eigSym(Cr, r);
  const Y = toSubspace(Xtest, nTest, p, B, r);
  const T = scatter(Y, r, 0, nTest);
  const variance = new Float64Array(r);
  for (let k = 0; k < r; k++) {
    let acc = 0;
    for (let i = 0; i < r; i++) {
      let ti = 0;
      for (let j = 0; j < r; j++) ti += T[i * r + j] * V[j * r + k];
      acc += V[i * r + k] * ti;
    }
    variance[k] = values[k] > 0 ? acc / values[k] : Infinity;
  }
  const eig = Float64Array.from(values);
  const sig = Array.from(values, (l) => Math.max(l, 1e-300));
  const d = Array.from(variance, (v, k) => v * values[k]);
  return { variance, eig, loglik: loglikFromEig(d, sig, r) };
}

/** Log-determinant of a symmetric positive-definite matrix (via Cholesky). */
export function logDet(A: ArrayLike<number>, n: number): number {
  const L = cholesky(A, n);
  let s = 0;
  for (let i = 0; i < n; i++) s += 2 * Math.log(L[i * n + i]);
  return s;
}
