/**
 * Entropy and complexity measures for single EEG channels, written to match
 * antropy 0.2.3 (sample_entropy, app_entropy, perm_entropy, lziv_complexity)
 * and Costa et al.'s multiscale entropy. See
 * src/lib/dsp/__tests__/complexity.test.ts for the comparison with Python.
 *
 * Also: phase-randomised surrogates and coloured-noise simulation, used to
 * show how much of an entropy value the power spectrum alone explains.
 */
import { fft, ifft } from './fft';
import { gaussian, rng } from './random';

/** Standard deviation with ddof 0 (numpy's default, used by antropy for r). */
export function std(x: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < x.length; i++) m += x[i];
  m /= x.length;
  let v = 0;
  for (let i = 0; i < x.length; i++) v += (x[i] - m) ** 2;
  return Math.sqrt(v / x.length);
}

/**
 * Sample entropy (Richman & Moorman 2000): -ln(A/B), where B counts pairs of
 * length-m templates within Chebyshev distance r and A the same pairs still
 * within r at length m+1. Self-matches are excluded; the N-m templates that
 * have a next point are used for both counts. Matches are |d| < r, as in
 * antropy's implementation. Default r = 0.2 SD. NaN if B = 0, Infinity if A = 0.
 */
export function sampleEntropy(x: ArrayLike<number>, m = 2, r?: number): number {
  const tol = r ?? 0.2 * std(x);
  const n = x.length;
  let A = 0;
  let B = 0;
  for (let i = 0; i < n - m; i++) {
    for (let j = i + 1; j < n - m; j++) {
      let k = 0;
      while (k < m && Math.abs(x[i + k] - x[j + k]) < tol) k++;
      if (k < m) continue;
      B++;
      if (Math.abs(x[i + m] - x[j + m]) < tol) A++;
    }
  }
  if (B === 0) return NaN;
  if (A === 0) return Infinity;
  return -Math.log(A / B);
}

/**
 * Approximate entropy (Pincus 1991): phi_m - phi_{m+1}, phi_m the mean log
 * fraction of length-m templates within Chebyshev distance r (|d| <= r),
 * self-matches included. Default r = 0.2 SD.
 */
export function approxEntropy(x: ArrayLike<number>, m = 2, r?: number): number {
  const tol = r ?? 0.2 * std(x);
  const n = x.length;
  const phi = (mm: number) => {
    const nt = n - mm + 1;
    let s = 0;
    for (let i = 0; i < nt; i++) {
      let c = 0;
      for (let j = 0; j < nt; j++) {
        let k = 0;
        while (k < mm && Math.abs(x[i + k] - x[j + k]) <= tol) k++;
        if (k === mm) c++;
      }
      s += Math.log(c / nt);
    }
    return s / nt;
  };
  return phi(m) - phi(m + 1);
}

/**
 * Permutation entropy (Bandt & Pompe 2002): Shannon entropy (bits) of the
 * ordinal patterns of `order` samples spaced `delay` apart; ties are ranked
 * by position. normalize divides by log2(order!).
 */
export function permutationEntropy(x: ArrayLike<number>, order = 3, delay = 1, normalize = true): number {
  const n = x.length - (order - 1) * delay;
  const counts = new Map<number, number>();
  const idx = Array.from({ length: order }, (_, i) => i);
  for (let t = 0; t < n; t++) {
    const o = idx.slice().sort((a, b) => x[t + a * delay] - x[t + b * delay] || a - b);
    let h = 0;
    for (let i = 0; i < order; i++) h += o[i] * order ** i;
    counts.set(h, (counts.get(h) ?? 0) + 1);
  }
  let pe = 0;
  for (const c of counts.values()) {
    const p = c / n;
    pe -= p * Math.log2(p);
  }
  if (!normalize) return pe;
  let fact = 1;
  for (let i = 2; i <= order; i++) fact *= i;
  return Math.min(1, Math.max(0, pe / Math.log2(fact)));
}

/** Median as numpy computes it (mean of the two middle values for even n). */
export function median(x: ArrayLike<number>): number {
  const s = Float64Array.from(x).sort();
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

/** Binary sequence x >= median(x) (the usual binarisation for LZC). */
export function binarize(x: ArrayLike<number>): Uint8Array {
  const md = median(x);
  return Uint8Array.from(x as ArrayLike<number>, (v) => (v >= md ? 1 : 0));
}

/** Number of distinct phrases in the Lempel-Ziv (1976) parsing of a sequence (antropy's algorithm). */
export function lzPhrases(s: ArrayLike<number>): number {
  let complexity = 1;
  let prefix = 1;
  let len = 1;
  let maxLen = 1;
  let pointer = 0;
  while (prefix + len <= s.length) {
    if (s[pointer + len - 1] === s[prefix + len - 1]) {
      len++;
    } else {
      maxLen = Math.max(len, maxLen);
      pointer++;
      if (pointer === prefix) {
        complexity++;
        prefix += maxLen;
        pointer = 0;
        maxLen = 1;
      }
      len = 1;
    }
  }
  if (len !== 1) complexity++;
  return complexity;
}

/**
 * Lempel-Ziv complexity of a signal binarised at its median. normalize
 * divides by n / log2(n), the asymptotic phrase count of a random binary
 * sequence, so white noise gives about 1.
 */
export function lzComplexity(x: ArrayLike<number>, normalize = true): number {
  const b = binarize(x);
  const c = lzPhrases(b);
  return normalize ? c / (b.length / Math.log2(b.length)) : c;
}

/** Coarse-graining at scale tau: means of consecutive non-overlapping windows of tau samples. */
export function coarseGrain(x: ArrayLike<number>, tau: number): Float64Array {
  const n = Math.floor(x.length / tau);
  const y = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    let s = 0;
    for (let i = 0; i < tau; i++) s += x[j * tau + i];
    y[j] = s / tau;
  }
  return y;
}

/**
 * Multiscale entropy (Costa et al. 2002): sample entropy of the coarse-grained
 * series at each scale, with r fixed at rFactor x SD of the original signal.
 */
export function multiscaleEntropy(x: ArrayLike<number>, scales: number[], m = 2, rFactor = 0.15): number[] {
  const r = rFactor * std(x);
  return scales.map((tau) => sampleEntropy(coarseGrain(x, tau), m, r));
}

/**
 * Phase-randomised surrogate: same amplitude spectrum (hence the same
 * autocorrelation and power spectrum), uniformly random Fourier phases.
 * Length must be a power of two. Phases are drawn for bins 1..n/2-1 in order.
 */
export function phaseRandomize(x: ArrayLike<number>, seed: number): Float64Array {
  const n = x.length;
  if (n & (n - 1)) throw new Error('phaseRandomize needs a power-of-two length');
  const re = Float64Array.from(x as ArrayLike<number>);
  const im = new Float64Array(n);
  fft(re, im);
  const rand = rng(seed);
  for (let k = 1; k < n / 2; k++) {
    const a = Math.hypot(re[k], im[k]);
    const ph = 2 * Math.PI * rand();
    re[k] = a * Math.cos(ph);
    im[k] = a * Math.sin(ph);
    re[n - k] = re[k];
    im[n - k] = -im[k];
  }
  ifft(re, im);
  return re;
}

export interface NoiseSpec {
  /** Aperiodic exponent chi in P(f) ~ 1/f^chi. */
  exponent: number;
  /** Alpha peak power relative to the aperiodic power at the peak frequency (0 = none). */
  alpha?: number;
  alphaFreq?: number;
  /** Gaussian SD of the alpha peak (Hz). */
  alphaWidth?: number;
}

/**
 * Gaussian noise with power spectrum 1/f^chi (+ optional Gaussian alpha
 * peak), made by shaping the spectrum of seeded white noise; unit SD. n must
 * be a power of two. The white noise is drawn with gaussian(rng(seed)).
 */
export function colouredNoise(n: number, sfreq: number, spec: NoiseSpec, seed: number): Float64Array {
  const { exponent, alpha = 0, alphaFreq = 10, alphaWidth = 1 } = spec;
  const g = gaussian(rng(seed));
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  for (let i = 0; i < n; i++) re[i] = g();
  fft(re, im);
  const ap10 = alphaFreq ** -exponent;
  for (let k = 0; k <= n / 2; k++) {
    const f = (k * sfreq) / n;
    const p = k === 0 ? 0 : f ** -exponent + alpha * ap10 * Math.exp(-((f - alphaFreq) ** 2) / (2 * alphaWidth ** 2));
    const a = Math.sqrt(p);
    re[k] *= a;
    im[k] *= a;
    if (k > 0 && k < n / 2) {
      re[n - k] = re[k];
      im[n - k] = -im[k];
    }
  }
  ifft(re, im);
  const s = std(re);
  let mu = 0;
  for (let i = 0; i < n; i++) mu += re[i];
  mu /= n;
  for (let i = 0; i < n; i++) re[i] = (re[i] - mu) / s;
  return re;
}
