/**
 * Beamformer helpers for the beamformer page, built on the shared LCMV in inverse.ts.
 *
 * DICS with real-valued filters (MNE's make_dics default, real_filter=True) is an LCMV filter
 * computed from the real part of a cross-spectral density matrix, with no noise covariance
 * (identity whitening) unless one is given; the power of a real filter w for a CSD C is wᵀ Re(C) w,
 * because the imaginary part of a Hermitian matrix is antisymmetric and drops out.
 */
import { avgRefRows, filterPower, makeLcmv, makeWhitener, projectCov, whitenGain, type GainMatrix, type LinearInverse } from './inverse';
import { eigSym } from './linalg';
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

/* ---------------------------------------------------------------------------------------------
 * Multi-source (multiple-constraint) LCMV and nulling beamformers.
 *
 * With G = [g_1 … g_k] (whitened leadfields of k locations) and the whitened, regularized data
 * covariance C, the filters W = (Gᵀ C⁻¹ G)⁻¹ Gᵀ C⁻¹ (k × channels) satisfy W G = I: row i passes
 * location i with unit gain and has zero gain at the other k − 1 locations. A nulling beamformer is
 * one such row, used for location i alone; a dual-source beamformer uses both rows of a pair.
 * Whitening, average reference and regularization follow makeLcmv in inverse.ts (MNE's
 * conventions), so with no extra constraint the row is exactly the single-source LCMV filter.
 * ------------------------------------------------------------------------------------------- */

export interface MultiPrep {
  /** Whitened dimension (channels − 1 with the average reference). */
  r: number;
  nChan: number;
  nSrc: number;
  /** Whitener, r × nChan. */
  W: Float64Array;
  /** Whitened leadfield, r × nSrc. */
  Gw: Float64Array;
  /** C⁻¹ G (whitened, regularized), r × nSrc. */
  CinvG: Float64Array;
  /** Whitened data covariance without regularization, r × r (for output power). */
  Cw: Float64Array;
}

export function prepareMulti(gain: GainMatrix, dataCov: ArrayLike<number>, noiseCov: ArrayLike<number>, opts: { reg?: number } = {}): MultiPrep {
  const reg = opts.reg ?? 0.05;
  const { nChan, nSrc } = gain;
  const g: GainMatrix = { G: avgRefRows(gain.G, nChan, nSrc), nChan, nSrc };
  const wh = makeWhitener(noiseCov, nChan, { avgRef: true });
  const r = wh.rank;
  const Gw = whitenGain(wh, g);
  const Cd = projectCov(dataCov, nChan);
  const WC = new Float64Array(r * nChan);
  for (let a = 0; a < r; a++)
    for (let c = 0; c < nChan; c++) {
      let s = 0;
      for (let d = 0; d < nChan; d++) s += wh.W[a * nChan + d] * Cd[d * nChan + c];
      WC[a * nChan + c] = s;
    }
  const Cw = new Float64Array(r * r);
  for (let a = 0; a < r; a++)
    for (let b = 0; b < r; b++) {
      let s = 0;
      for (let c = 0; c < nChan; c++) s += WC[a * nChan + c] * wh.W[b * nChan + c];
      Cw[a * r + b] = s;
    }
  let tr = 0;
  for (let a = 0; a < r; a++) tr += Cw[a * r + a];
  const Creg = Float64Array.from(Cw);
  for (let a = 0; a < r; a++) Creg[a * r + a] += (reg * tr) / nChan; // as makeLcmv
  const { values, vectors: U } = eigSym(Creg, r);
  const Cinv = new Float64Array(r * r);
  for (let k = 0; k < r; k++) {
    const f = 1 / values[k];
    for (let a = 0; a < r; a++) {
      const ua = U[a * r + k] * f;
      for (let b = 0; b < r; b++) Cinv[a * r + b] += ua * U[b * r + k];
    }
  }
  const CinvG = new Float64Array(r * nSrc);
  for (let a = 0; a < r; a++)
    for (let b = 0; b < r; b++) {
      const c = Cinv[a * r + b];
      const ob = b * nSrc;
      const oa = a * nSrc;
      for (let j = 0; j < nSrc; j++) CinvG[oa + j] += c * Gw[ob + j];
    }
  return { r, nChan, nSrc, W: wh.W, Gw, CinvG, Cw };
}

/** Solve the small system A x = b (k × k, Gaussian elimination with partial pivoting). */
function solveSmall(A: Float64Array, b: Float64Array, k: number): Float64Array | null {
  const M = Float64Array.from(A);
  const x = Float64Array.from(b);
  for (let c = 0; c < k; c++) {
    let p = c;
    for (let i = c + 1; i < k; i++) if (Math.abs(M[i * k + c]) > Math.abs(M[p * k + c])) p = i;
    if (Math.abs(M[p * k + c]) < 1e-300) return null;
    if (p !== c) {
      for (let j = 0; j < k; j++) [M[c * k + j], M[p * k + j]] = [M[p * k + j], M[c * k + j]];
      [x[c], x[p]] = [x[p], x[c]];
    }
    for (let i = c + 1; i < k; i++) {
      const f = M[i * k + c] / M[c * k + c];
      for (let j = c; j < k; j++) M[i * k + j] -= f * M[c * k + j];
      x[i] -= f * x[c];
    }
  }
  for (let c = k - 1; c >= 0; c--) {
    let s = x[c];
    for (let j = c + 1; j < k; j++) s -= M[c * k + j] * x[j];
    x[c] = s / M[c * k + c];
  }
  return x;
}

/**
 * Whitened unit-gain weights of the k locations idx (k × r, row i: unit gain at idx[i], zero at
 * the others). Null when the constraints are (nearly) collinear, e.g. a location paired with itself.
 */
export function multiWeightsWhite(prep: MultiPrep, idx: number[]): Float64Array | null {
  const { r, nSrc, Gw, CinvG } = prep;
  const k = idx.length;
  const A = new Float64Array(k * k);
  for (let a = 0; a < k; a++)
    for (let b = 0; b < k; b++) {
      let s = 0;
      for (let c = 0; c < r; c++) s += Gw[c * nSrc + idx[a]] * CinvG[c * nSrc + idx[b]];
      A[a * k + b] = s;
    }
  // collinearity check: the Gram matrix of the constraints in the C⁻¹ metric
  let diag = 1;
  for (let a = 0; a < k; a++) diag *= A[a * k + a];
  if (k > 1) {
    const L = Float64Array.from(A);
    let det = 1; // determinant via elimination
    for (let c = 0; c < k; c++) {
      const piv = L[c * k + c];
      det *= piv;
      if (Math.abs(piv) < 1e-300) break;
      for (let i = c + 1; i < k; i++) {
        const f = L[i * k + c] / piv;
        for (let j = c; j < k; j++) L[i * k + j] -= f * L[c * k + j];
      }
    }
    if (!(det / diag > 1e-9)) return null;
  }
  const out = new Float64Array(k * r);
  for (let i = 0; i < k; i++) {
    const e = new Float64Array(k);
    e[i] = 1;
    const x = solveSmall(A, e, k);
    if (!x) return null;
    for (let c = 0; c < r; c++) {
      let s = 0;
      for (let b = 0; b < k; b++) s += CinvG[c * nSrc + idx[b]] * x[b];
      out[i * r + c] = s;
    }
  }
  return out;
}

/** Channel-space unit-gain weights (k × nChan): the whitened weights times the whitener. */
export function multiWeights(prep: MultiPrep, idx: number[]): Float64Array | null {
  const w = multiWeightsWhite(prep, idx);
  if (!w) return null;
  const { r, nChan, W } = prep;
  const k = idx.length;
  const out = new Float64Array(k * nChan);
  for (let i = 0; i < k; i++)
    for (let a = 0; a < r; a++) {
      const wa = w[i * r + a];
      for (let c = 0; c < nChan; c++) out[i * nChan + c] += wa * W[a * nChan + c];
    }
  return out;
}

function quad(Cw: Float64Array, r: number, x: Float64Array, xo: number, y: Float64Array, yo: number): number {
  let s = 0;
  for (let a = 0; a < r; a++) {
    let t = 0;
    for (let b = 0; b < r; b++) t += Cw[a * r + b] * y[yo + b];
    s += x[xo + a] * t;
  }
  return s;
}

export interface ConstrainedMap {
  /** Output power over the noise passed by the same filter, dB (NaN where the constraints collide). */
  db: Float32Array;
  /** Noise power passed by the unit-gain filter (whitened noise has identity covariance), (nA·m)². */
  noiseGain: Float64Array;
}

/**
 * Scan every location j with the filter that passes j and has zero gain at partners(j) (none = the
 * single-source LCMV). The ratio of output power to noise power is independent of the weight
 * normalization, so it equals the unit-noise-gain map of makeLcmv when there are no partners.
 */
export function constrainedMap(prep: MultiPrep, partners: (j: number) => number[]): ConstrainedMap {
  const { r, nSrc, Cw } = prep;
  const db = new Float32Array(nSrc);
  const noiseGain = new Float64Array(nSrc);
  for (let j = 0; j < nSrc; j++) {
    const idx = [j, ...partners(j)];
    const w = multiWeightsWhite(prep, idx);
    if (!w) {
      db[j] = NaN;
      noiseGain[j] = NaN;
      continue;
    }
    let nn = 0;
    for (let a = 0; a < r; a++) nn += w[a] * w[a];
    db[j] = 10 * Math.log10(quad(Cw, r, w, 0, w, 0) / nn);
    noiseGain[j] = nn;
  }
  return { db, noiseGain };
}

/**
 * Both outputs of the dual-source filter for locations i and j: unit-gain powers (nA·m)², the
 * power over noise of each (dB), the correlation of the two outputs (which includes the noise
 * passed by the filters, so it underestimates the source correlation) and the correlation after
 * subtracting the noise covariance passed by the filters (whitened noise: identity).
 */
export function pairEstimate(prep: MultiPrep, i: number, j: number): { p: [number, number]; db: [number, number]; rho: number; rhoSource: number } | null {
  const { r, Cw } = prep;
  const w = multiWeightsWhite(prep, [i, j]);
  if (!w) return null;
  const p1 = quad(Cw, r, w, 0, w, 0);
  const p2 = quad(Cw, r, w, r, w, r);
  const c12 = quad(Cw, r, w, 0, w, r);
  let n1 = 0;
  let n2 = 0;
  for (let a = 0; a < r; a++) {
    n1 += w[a] * w[a];
    n2 += w[r + a] * w[r + a];
  }
  let n12 = 0;
  for (let a = 0; a < r; a++) n12 += w[a] * w[r + a];
  return {
    p: [p1, p2],
    db: [10 * Math.log10(p1 / n1), 10 * Math.log10(p2 / n2)],
    rho: c12 / Math.sqrt(p1 * p2),
    rhoSource: (c12 - n12) / Math.sqrt((p1 - n1) * (p2 - n2)),
  };
}

/**
 * Mirror partner of every source: the source of the other hemisphere nearest to its mirror image
 * (x → −x) in the positions given (nSrc × 3, hemisphere 0 = sources 0..nLh−1).
 */
export function mirrorPartners(pos: ArrayLike<number>, nLh: number, nSrc: number): Int32Array {
  const out = new Int32Array(nSrc);
  for (let j = 0; j < nSrc; j++) {
    const x = -pos[3 * j];
    const y = pos[3 * j + 1];
    const z = pos[3 * j + 2];
    const [lo, hi] = j < nLh ? [nLh, nSrc] : [0, nLh];
    let best = lo;
    let bd = Infinity;
    for (let q = lo; q < hi; q++) {
      const d = (pos[3 * q] - x) ** 2 + (pos[3 * q + 1] - y) ** 2 + (pos[3 * q + 2] - z) ** 2;
      if (d < bd) {
        bd = d;
        best = q;
      }
    }
    out[j] = best;
  }
  return out;
}
