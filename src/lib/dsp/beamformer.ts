/**
 * Beamformer helpers for the beamformer page, built on the shared LCMV in inverse.ts.
 *
 * DICS with real-valued filters (MNE's make_dics default, real_filter=True) is an LCMV filter
 * computed from the real part of a cross-spectral density matrix, with no noise covariance
 * (identity whitening) unless one is given; the power of a real filter w for a CSD C is wᵀ Re(C) w,
 * because the imaginary part of a Hermitian matrix is antisymmetric and drops out.
 */
import { filterPower, makeLcmv, type GainMatrix, type LinearInverse } from './inverse';
import { gaussian, rng } from './random';

export interface DicsOptions {
  reg?: number;
  weightNorm?: 'unit-noise-gain' | 'unit-gain';
  /** Noise CSD (real part); default identity, as MNE without noise_csd. */
  noiseCsd?: ArrayLike<number>;
}

function identity(n: number): Float64Array {
  const I = new Float64Array(n * n);
  for (let i = 0; i < n; i++) I[i * n + i] = 1;
  return I;
}

/** DICS spatial filters (fixed orientation) from the real part of a CSD matrix. */
export function makeDics(gain: GainMatrix, csdReal: ArrayLike<number>, opts: DicsOptions = {}): LinearInverse {
  return makeLcmv(gain, csdReal, opts.noiseCsd ?? identity(gain.nChan), {
    reg: opts.reg ?? 0.05,
    weightNorm: opts.weightNorm ?? 'unit-noise-gain',
  });
}

/**
 * Contrast of two conditions with a common filter (computed from their mean CSD, as MNE's tutorials
 * recommend): log10(P_active / P_baseline) per source. Negative = desynchronization.
 */
export function dicsContrast(gain: GainMatrix, active: ArrayLike<number>, baseline: ArrayLike<number>, opts: DicsOptions = {}): { logRatio: Float64Array; pActive: Float64Array; pBase: Float64Array } {
  const n = gain.nChan;
  const mean = new Float64Array(n * n);
  for (let i = 0; i < n * n; i++) mean[i] = 0.5 * (active[i] + baseline[i]);
  const filt = makeDics(gain, mean, opts);
  const pActive = filterPower(filt, active);
  const pBase = filterPower(filt, baseline);
  const logRatio = new Float64Array(gain.nSrc);
  for (let j = 0; j < gain.nSrc; j++) logRatio[j] = Math.log10(pActive[j] / pBase[j]);
  return { logRatio, pActive, pBase };
}

/**
 * Sensor covariance of two sources with variances s1², s2² and correlation ρ, plus a noise
 * covariance: C = g1 g1ᵀ s1² + g2 g2ᵀ s2² + ρ s1 s2 (g1 g2ᵀ + g2 g1ᵀ) + N. With nSamples, the
 * covariance is instead estimated from that many simulated samples (seeded), which is what a real
 * analysis has to do.
 */
export function twoSourceCov(g1: ArrayLike<number>, g2: ArrayLike<number>, s1: number, s2: number, rho: number, noiseCov: ArrayLike<number>, nSamples?: number, seed = 1): Float64Array {
  const n = g1.length;
  if (!nSamples) {
    const C = Float64Array.from(noiseCov as ArrayLike<number>);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++)
        C[i * n + j] += g1[i] * g1[j] * s1 * s1 + g2[i] * g2[j] * s2 * s2 + rho * s1 * s2 * (g1[i] * g2[j] + g2[i] * g1[j]);
    return C;
  }
  // Simulated samples: sources with the given correlation, noise drawn from N (Cholesky).
  const gauss = gaussian(rng(seed));
  const L = choleskyPsd(noiseCov, n);
  const C = new Float64Array(n * n);
  const x = new Float64Array(n);
  const z = new Float64Array(n);
  const r2 = Math.sqrt(Math.max(0, 1 - rho * rho));
  for (let t = 0; t < nSamples; t++) {
    const a = gauss();
    const b = rho * a + r2 * gauss();
    for (let i = 0; i < n; i++) z[i] = gauss();
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let k = 0; k <= i; k++) s += L[i * n + k] * z[k];
      x[i] = g1[i] * s1 * a + g2[i] * s2 * b + s;
    }
    for (let i = 0; i < n; i++) {
      const xi = x[i];
      for (let j = 0; j <= i; j++) C[i * n + j] += xi * x[j];
    }
  }
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      C[i * n + j] /= nSamples;
      C[j * n + i] = C[i * n + j];
    }
  return C;
}

function choleskyPsd(A: ArrayLike<number>, n: number): Float64Array {
  let tr = 0;
  for (let i = 0; i < n; i++) tr += A[i * n + i];
  const ridge = 1e-10 * (tr / n);
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j] + (i === j ? ridge : 0);
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      L[i * n + j] = i === j ? Math.sqrt(Math.max(s, 0)) : s / (L[j * n + j] || 1);
    }
  return L;
}

/**
 * A background-noise covariance: nBg evenly spaced cortical sources (indices ⌊i·nSrc/nBg⌋, so the
 * same in any language) of the given RMS amplitude (nA·m), uncorrelated, plus white sensor noise of
 * the given standard deviation (µV), average-referenced.
 */
export function backgroundNoiseCov(gain: GainMatrix, nBg = 200, amp = 3, sensorSd = 1): Float64Array {
  const { nChan: n, nSrc, G } = gain;
  const C = new Float64Array(n * n);
  for (let k = 0; k < nBg; k++) {
    const j = Math.floor((k * nSrc) / nBg);
    for (let a = 0; a < n; a++) {
      const ga = G[a * nSrc + j] * amp;
      if (ga === 0) continue;
      for (let b = 0; b < n; b++) C[a * n + b] += ga * G[b * nSrc + j] * amp;
    }
  }
  for (let a = 0; a < n; a++) C[a * n + a] += sensorSd * sensorSd;
  // average reference: P C P
  const rowMean = new Float64Array(n);
  let all = 0;
  for (let a = 0; a < n; a++) {
    let s = 0;
    for (let b = 0; b < n; b++) s += C[a * n + b];
    rowMean[a] = s / n;
    all += s;
  }
  all /= n * n;
  for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) C[a * n + b] += -rowMean[a] - rowMean[b] + all;
  return C;
}
