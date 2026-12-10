/**
 * Computations behind the source/noise-covariance demos (pure, shared with the tests).
 */
import type { N170Baseline } from '../../../lib/data/erpcoreSource';
import { makeWhitener } from '../../../lib/dsp/inverse';
import { estimateCov, stackEpochs, whiteningCheck, type CovEstimate, type CovMethod } from '../../../lib/dsp/noiseCov';

/** Estimation epochs (even positions, in recording order) and held-out epochs (odd positions). */
export function splitEpochs(n: number): { train: number[]; test: number[] } {
  const all = Array.from({ length: n }, (_, i) => i);
  return { train: all.filter((i) => i % 2 === 0), test: all.filter((i) => i % 2 === 1) };
}

export interface SamplesResult {
  est: CovEstimate;
  nSamples: number;
  /** Eigenvalues of the estimate (descending, rank p − 1), µV². */
  eig: Float64Array;
  /** Held-out variance along each whitened direction (ideal 1). */
  variance: Float64Array;
  /** Mean held-out Gaussian log-likelihood per sample (nats). */
  loglik: number;
  /** Eigenvalues of the covariance of all held-out samples (a reference spectrum). */
  refEig: Float64Array;
}

const cache = new WeakMap<N170Baseline, { X: Float64Array; n: number; p: number; refEig: Float64Array }>();

function heldOut(b: N170Baseline) {
  let h = cache.get(b);
  if (!h) {
    const { test } = splitEpochs(b.epochs.length);
    const s = stackEpochs(b.epochs, test);
    const ref = estimateCov(s.X, s.n, s.p, 'empirical');
    const chk = whiteningCheck(ref.C, s.p, s.X, s.n);
    h = { ...s, refEig: chk.eig };
    cache.set(b, h);
  }
  return h;
}

/** Estimate the covariance from the first k estimation epochs and test it on the held-out epochs. */
export function samplesResult(b: N170Baseline, k: number, method: CovMethod): SamplesResult {
  const { train } = splitEpochs(b.epochs.length);
  const s = stackEpochs(b.epochs, train.slice(0, k));
  const est = estimateCov(s.X, s.n, s.p, method);
  const h = heldOut(b);
  const chk = whiteningCheck(est.C, s.p, h.X, h.n);
  return { est, nSamples: s.n, eig: chk.eig, variance: chk.variance, loglik: chk.loglik, refEig: h.refEig };
}

/**
 * Whitened global field power: √(Σ_k (W x_t)_k² / rank) with W the whitener of C (average reference,
 * rank p − 1). With the right covariance it is about 1 wherever there is only noise.
 */
export function whitenedGfp(C: ArrayLike<number>, data: ArrayLike<number>[]): Float64Array {
  const p = data.length;
  const wh = makeWhitener(C, p);
  const nT = data[0].length;
  const out = new Float64Array(nT);
  for (let t = 0; t < nT; t++) {
    let acc = 0;
    for (let k = 0; k < wh.rank; k++) {
      let s = 0;
      for (let c = 0; c < p; c++) s += wh.W[k * p + c] * data[c][t];
      acc += s * s;
    }
    out[t] = Math.sqrt(acc / wh.rank);
  }
  return out;
}

export function meanOver(x: ArrayLike<number>, from: number, to: number): number {
  let s = 0;
  for (let i = from; i <= to; i++) s += x[i];
  return s / (to - from + 1);
}
