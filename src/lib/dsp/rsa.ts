/**
 * Representational similarity analysis: dissimilarity measures between condition patterns,
 * RDM comparison (Pearson, Spearman, Kendall's tau-a) and the noise ceiling.
 *
 * Conventions follow rsatoolbox 1.0 (tested in src/lib/dsp/__tests__/rsa.test.ts):
 * - RDMs are condensed vectors of the upper triangle, row by row (scipy pdist / numpy
 *   triu_indices(n, 1) order).
 * - Euclidean and Mahalanobis distances are squared and divided by the number of channels;
 *   crossnobis is the cross-validated version: (a1 - b1)ᵀ Σ⁻¹ (a2 - b2) / nChan, averaged over
 *   the fold pairs.
 * - The noise ceiling pools RDMs as rsatoolbox's pool_rdm does: z-scored for Pearson,
 *   rank-transformed for Spearman and tau-a.
 */
import { eigSym } from './linalg';

export type Distance = 'correlation' | 'euclidean' | 'mahalanobis' | 'crossnobis';
export type RdmCompare = 'pearson' | 'spearman' | 'tau-a';

/** Number of condition pairs. */
export const nPairs = (n: number) => (n * (n - 1)) / 2;

/** Index of pair (i, j), i < j, in a condensed vector of n conditions. */
export function pairIndex(i: number, j: number, n: number): number {
  if (i > j) [i, j] = [j, i];
  return i * n - (i * (i + 1)) / 2 + (j - i - 1);
}

/** Inverse square root Σ^(-1/2) of a symmetric positive-definite matrix (n × n, row-major). */
export function whitener(cov: ArrayLike<number>, n: number): Float64Array {
  const { values, vectors } = eigSym(cov, n);
  const W = new Float64Array(n * n);
  for (let k = 0; k < n; k++) {
    const s = 1 / Math.sqrt(Math.max(values[k], 1e-30));
    for (let i = 0; i < n; i++) {
      const vik = vectors[i * n + k] * s;
      for (let j = 0; j < n; j++) W[i * n + j] += vik * vectors[j * n + k];
    }
  }
  return W;
}

/** Apply a whitener to each pattern (rows of length n). */
export function whiten(patterns: ArrayLike<number>[], W: ArrayLike<number>, n: number): Float64Array[] {
  return patterns.map((p) => {
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < n; j++) s += W[i * n + j] * p[j];
      out[i] = s;
    }
    return out;
  });
}

/** Correlation distance 1 − r between patterns (r across channels). */
export function correlationRdm(patterns: ArrayLike<number>[]): Float64Array {
  const K = patterns.length;
  const z = patterns.map((p) => {
    const n = p.length;
    let m = 0;
    for (let i = 0; i < n; i++) m += p[i] / n;
    const c = Float64Array.from({ length: n }, (_, i) => p[i] - m);
    let ss = 0;
    for (let i = 0; i < n; i++) ss += c[i] * c[i];
    const s = Math.sqrt(ss) || 1;
    for (let i = 0; i < n; i++) c[i] /= s;
    return c;
  });
  const out = new Float64Array(nPairs(K));
  let k = 0;
  for (let i = 0; i < K; i++)
    for (let j = i + 1; j < K; j++) {
      let r = 0;
      for (let c = 0; c < z[i].length; c++) r += z[i][c] * z[j][c];
      out[k++] = 1 - r;
    }
  return out;
}

/** Squared Euclidean distance per channel. Pass whitened patterns to get the Mahalanobis distance. */
export function euclideanRdm(patterns: ArrayLike<number>[]): Float64Array {
  const K = patterns.length;
  const n = patterns[0].length;
  const out = new Float64Array(nPairs(K));
  let k = 0;
  for (let i = 0; i < K; i++)
    for (let j = i + 1; j < K; j++) {
      let s = 0;
      for (let c = 0; c < n; c++) {
        const d = patterns[i][c] - patterns[j][c];
        s += d * d;
      }
      out[k++] = s / n;
    }
  return out;
}

/** Cross-validated squared Euclidean distance per channel between independent folds of the same
 * conditions (folds[f][condition][channel]); averaged over all ordered pairs of different folds.
 * Pass whitened patterns for crossnobis. Unbiased: zero on average when the conditions do not differ. */
export function crossValidatedRdm(folds: ArrayLike<number>[][]): Float64Array {
  const F = folds.length;
  const K = folds[0].length;
  const n = folds[0][0].length;
  const out = new Float64Array(nPairs(K));
  let nf = 0;
  for (let a = 0; a < F; a++)
    for (let b = 0; b < F; b++) {
      if (a === b) continue;
      nf++;
      let k = 0;
      for (let i = 0; i < K; i++)
        for (let j = i + 1; j < K; j++) {
          let s = 0;
          for (let c = 0; c < n; c++) s += (folds[a][i][c] - folds[a][j][c]) * (folds[b][i][c] - folds[b][j][c]);
          out[k++] += s / n;
        }
    }
  for (let k = 0; k < out.length; k++) out[k] /= nf;
  return out;
}

/** Ranks with ties given their average rank (1-based). */
export function rankdata(x: ArrayLike<number>): Float64Array {
  const n = x.length;
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => x[a] - x[b]);
  const r = new Float64Array(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && x[idx[j + 1]] === x[idx[i]]) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) r[idx[k]] = avg;
    i = j + 1;
  }
  return r;
}

export function pearson(x: ArrayLike<number>, y: ArrayLike<number>): number {
  const n = x.length;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += x[i] / n;
    my += y[i] / n;
  }
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    const a = x[i] - mx;
    const b = y[i] - my;
    sxy += a * b;
    sxx += a * a;
    syy += b * b;
  }
  return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : NaN;
}

export function spearman(x: ArrayLike<number>, y: ArrayLike<number>): number {
  return pearson(rankdata(x), rankdata(y));
}

/** Kendall's tau-a: (concordant − discordant) / (n(n−1)/2); pairs tied in either variable count as
 * neither, so a model RDM with many ties is not rewarded for predicting them (Nili et al. 2014). */
export function kendallTauA(x: ArrayLike<number>, y: ArrayLike<number>): number {
  const n = x.length;
  let s = 0;
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) s += Math.sign(x[i] - x[j]) * Math.sign(y[i] - y[j]);
  return s / ((n * (n - 1)) / 2);
}

export function compareRdms(a: ArrayLike<number>, b: ArrayLike<number>, method: RdmCompare): number {
  if (method === 'pearson') return pearson(a, b);
  if (method === 'spearman') return spearman(a, b);
  return kendallTauA(a, b);
}

/** Pool RDMs into the RDM that best predicts them under the given comparison (rsatoolbox pool_rdm). */
export function poolRdms(rdms: ArrayLike<number>[], method: RdmCompare): Float64Array {
  const P = rdms[0].length;
  const out = new Float64Array(P);
  for (const v of rdms) {
    let w: Float64Array;
    if (method === 'pearson') {
      let m = 0;
      for (let i = 0; i < P; i++) m += v[i] / P;
      let ss = 0;
      for (let i = 0; i < P; i++) ss += (v[i] - m) ** 2;
      const sd = Math.sqrt(ss / P) || 1;
      w = Float64Array.from({ length: P }, (_, i) => (v[i] - m) / sd);
    } else w = rankdata(v);
    for (let i = 0; i < P; i++) out[i] += w[i];
  }
  // Divide once at the end, so that equal rank sums stay exactly equal (ties matter for Spearman and tau-a)
  for (let i = 0; i < P; i++) out[i] /= rdms.length;
  return out;
}

/** Noise ceiling (Nili et al. 2014), as rsatoolbox's boot_noise_ceiling: the upper bound compares
 * each participant's RDM with the pooled RDM of all participants (including them), the lower bound
 * with the pooled RDM of the others. */
export function noiseCeiling(rdms: ArrayLike<number>[], method: RdmCompare): { lower: number; upper: number } {
  const all = poolRdms(rdms, method);
  let lo = 0;
  let up = 0;
  rdms.forEach((v, i) => {
    const others = poolRdms(
      rdms.filter((_, j) => j !== i),
      method,
    );
    lo += compareRdms(others, v, method) / rdms.length;
    up += compareRdms(all, v, method) / rdms.length;
  });
  return { lower: lo, upper: up };
}

/** Mean, standard error and one-sample t across participants. */
export function groupStats(x: ArrayLike<number>): { mean: number; sem: number; t: number } {
  const n = x.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += x[i] / n;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += (x[i] - m) ** 2;
  const sem = Math.sqrt(ss / (n - 1) / n);
  return { mean: m, sem, t: m / sem };
}
