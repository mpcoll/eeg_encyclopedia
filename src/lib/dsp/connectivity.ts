/**
 * Sensor-level spectral connectivity between pairs of signals, over epochs.
 *
 * Mirrors mne-connectivity's spectral_connectivity_epochs (version 0.9) for the bivariate
 * methods 'coh', 'cohy', 'imcoh', 'plv', 'ciplv', 'ppc', 'pli', 'pli2_unbiased', 'dpli', 'wpli'
 * and 'wpli2_debiased', in its 'multitaper' (non-adaptive weights) and 'cwt_morlet' modes, plus
 * Pascual-Marqui's lagged coherence ('lagged'), which mne-connectivity does not offer.
 *
 * Every method is a statistic over epochs of the per-epoch cross-spectrum S_xy (and, for the
 * coherence family, the auto-spectra S_xx, S_yy):
 *   multitaper: S_xy = Σ_k λ_k X_k Ȳ_k / Σ_k λ_k (one value per epoch and frequency bin)
 *   Morlet:     S_xy = X Ȳ (one value per epoch, frequency and time point)
 * where X_k is the Fourier transform of the demeaned epoch times the k-th DPSS taper and λ_k its
 * concentration ratio, or X the wavelet coefficient. Constant factors (MNE's 2/Σλ) cancel in every
 * measure, so they are left out.
 */
import { fft, ifft } from './fft';
import { morlet } from './morlet';
import { multitaperParams } from './spectrum';

export type ConnMethod =
  | 'coh'
  | 'imcoh'
  | 'lagged'
  | 'plv'
  | 'ciplv'
  | 'ppc'
  | 'pli'
  | 'pli2_unbiased'
  | 'dpli'
  | 'wpli'
  | 'wpli2_debiased';

export const CONN_METHODS: ConnMethod[] = ['coh', 'imcoh', 'lagged', 'plv', 'ciplv', 'ppc', 'pli', 'pli2_unbiased', 'dpli', 'wpli', 'wpli2_debiased'];

/** Display names. */
export const CONN_LABELS: Record<ConnMethod, string> = {
  coh: 'Coherence (|coherency|)',
  imcoh: 'Imaginary coherency',
  lagged: 'Lagged coherence',
  plv: 'PLV',
  ciplv: 'Corrected imaginary PLV',
  ppc: 'PPC',
  pli: 'PLI',
  pli2_unbiased: 'Unbiased squared PLI',
  dpli: 'Directed PLI',
  wpli: 'wPLI',
  wpli2_debiased: 'Debiased squared wPLI',
};

/**
 * Complex spectral coefficients of every epoch and signal.
 * Index of (epoch e, signal s, taper k, frequency f, time t):
 *   (((e * nSignals + s) * nTapers + k) * nFreqs + f) * nTimes + t.
 */
export interface SpectralCoefs {
  mode: 'multitaper' | 'morlet';
  nEpochs: number;
  nSignals: number;
  /** Multitaper: number of DPSS tapers; Morlet: 1. */
  nTapers: number;
  nFreqs: number;
  /** Multitaper: 1; Morlet: number of time points kept. */
  nTimes: number;
  freqs: number[];
  /** Taper weights λ_k (concentration ratios); Morlet: [1]. */
  weights: Float64Array;
  re: Float64Array;
  im: Float64Array;
}

/** Per-epoch cross- and auto-spectra of one pair, n observations per (frequency, time) cell. */
export interface PairSpectra {
  nEpochs: number;
  nFreqs: number;
  nTimes: number;
  /** Index (e * nFreqs + f) * nTimes + t. */
  sxyRe: Float64Array;
  sxyIm: Float64Array;
  sxx: Float64Array;
  syy: Float64Array;
}

export type Epochs = ArrayLike<ArrayLike<number>>[]; // epochs[e][signal][time]

export interface MultitaperCoefOptions {
  fmin?: number;
  fmax?: number;
  /** Full bandwidth in Hz (mne-connectivity's mt_bandwidth); default NW = 4. */
  bandwidth?: number;
  /** Keep only tapers with concentration > 0.9 (default true, as mne-connectivity). */
  lowBias?: boolean;
}

/**
 * Tapered Fourier coefficients of each epoch (mne-connectivity mode='multitaper',
 * mt_adaptive=False). Frequencies are the rfft bins k·sfreq/n with fmin ≤ f ≤ fmax.
 */
export function multitaperCoefs(epochs: Epochs, sfreq: number, opts: MultitaperCoefOptions = {}): SpectralCoefs {
  const nEpochs = epochs.length;
  const nSignals = epochs[0].length;
  const n = epochs[0][0].length;
  const { tapers, ratios } = multitaperParams(n, sfreq, opts.bandwidth, opts.lowBias ?? true);
  const fmin = opts.fmin ?? 0;
  const fmax = opts.fmax ?? Infinity;
  const bins: number[] = [];
  for (let b = 0; b <= Math.floor(n / 2); b++) {
    const f = (b * sfreq) / n;
    if (f >= fmin && f <= fmax) bins.push(b);
  }
  const nT = tapers.length;
  const nF = bins.length;
  const re = new Float64Array(nEpochs * nSignals * nT * nF);
  const im = new Float64Array(re.length);
  const bre = new Float64Array(n);
  const bim = new Float64Array(n);
  const pow2 = (n & (n - 1)) === 0;
  for (let e = 0; e < nEpochs; e++) {
    for (let s = 0; s < nSignals; s++) {
      const x = epochs[e][s];
      let mean = 0;
      for (let i = 0; i < n; i++) mean += x[i];
      mean /= n;
      for (let k = 0; k < nT; k++) {
        const tp = tapers[k];
        for (let i = 0; i < n; i++) {
          bre[i] = (x[i] - mean) * tp[i];
          bim[i] = 0;
        }
        const base = ((e * nSignals + s) * nT + k) * nF;
        if (pow2) {
          fft(bre, bim);
          for (let j = 0; j < nF; j++) {
            re[base + j] = bre[bins[j]];
            im[base + j] = bim[bins[j]];
          }
        } else {
          // Direct DFT at the bins we need (n is small in the demos).
          for (let j = 0; j < nF; j++) {
            const w = (-2 * Math.PI * bins[j]) / n;
            let sr = 0;
            let si = 0;
            for (let i = 0; i < n; i++) {
              sr += bre[i] * Math.cos(w * i);
              si += bre[i] * Math.sin(w * i);
            }
            re[base + j] = sr;
            im[base + j] = si;
          }
        }
      }
    }
  }
  return {
    mode: 'multitaper',
    nEpochs,
    nSignals,
    nTapers: nT,
    nFreqs: nF,
    nTimes: 1,
    freqs: bins.map((b) => (b * sfreq) / n),
    weights: Float64Array.from(ratios),
    re,
    im,
  };
}

export interface MorletCoefOptions {
  freqs: number[];
  /** Cycles per wavelet (mne-connectivity's cwt_n_cycles, default 7). */
  nCycles?: number | number[];
  /** Keep time points [tminIdx, tmaxIdx) after convolving the whole epoch (default: all). */
  tminIdx?: number;
  tmaxIdx?: number;
  /** Keep every decim-th of those time points (default 1). */
  decim?: number;
}

/**
 * Complex Morlet wavelet coefficients (mne-connectivity mode='cwt_morlet': MNE wavelets with
 * zero_mean=True, FFT convolution in 'same' mode). As in mne-connectivity, the time window
 * (tmin/tmax) is cut BEFORE convolving: pass already-cropped epochs to match it; tminIdx/tmaxIdx
 * here crop after convolution instead (fewer edge effects).
 */
export function morletCoefs(epochs: Epochs, sfreq: number, opts: MorletCoefOptions): SpectralCoefs {
  const nEpochs = epochs.length;
  const nSignals = epochs[0].length;
  const n = epochs[0][0].length;
  const { freqs } = opts;
  const nc = opts.nCycles ?? 7;
  const cycles = typeof nc === 'number' ? freqs.map(() => nc) : nc;
  const t0 = opts.tminIdx ?? 0;
  const t1 = opts.tmaxIdx ?? n;
  const decim = opts.decim ?? 1;
  const keep: number[] = [];
  for (let t = t0; t < t1; t += decim) keep.push(t);
  const wavelets = freqs.map((f, i) => morlet(sfreq, f, cycles[i], 'mne', true));
  const maxLen = Math.max(...wavelets.map((w) => w.re.length));
  let nfft = 1;
  while (nfft < n + maxLen - 1) nfft <<= 1;
  const wF = wavelets.map((w) => {
    const r = new Float64Array(nfft);
    const i = new Float64Array(nfft);
    r.set(w.re);
    i.set(w.im);
    fft(r, i);
    return { r, i, L: w.re.length };
  });
  const nF = freqs.length;
  const nT = keep.length;
  const re = new Float64Array(nEpochs * nSignals * nF * nT);
  const im = new Float64Array(re.length);
  const xr = new Float64Array(nfft);
  const xi = new Float64Array(nfft);
  const br = new Float64Array(nfft);
  const bi = new Float64Array(nfft);
  for (let e = 0; e < nEpochs; e++) {
    for (let s = 0; s < nSignals; s++) {
      xr.fill(0);
      xi.fill(0);
      const x = epochs[e][s];
      for (let i = 0; i < n; i++) xr[i] = x[i];
      fft(xr, xi);
      for (let fi = 0; fi < nF; fi++) {
        const W = wF[fi];
        for (let k = 0; k < nfft; k++) {
          br[k] = xr[k] * W.r[k] - xi[k] * W.i[k];
          bi[k] = xr[k] * W.i[k] + xi[k] * W.r[k];
        }
        ifft(br, bi);
        const start = Math.floor((W.L - 1) / 2);
        const base = ((e * nSignals + s) * nF + fi) * nT;
        for (let j = 0; j < nT; j++) {
          re[base + j] = br[start + keep[j]];
          im[base + j] = bi[start + keep[j]];
        }
      }
    }
  }
  return { mode: 'morlet', nEpochs, nSignals, nTapers: 1, nFreqs: nF, nTimes: nT, freqs: [...freqs], weights: new Float64Array([1]), re, im };
}

/**
 * Wrap complex analytic signals (e.g. from filter-Hilbert or a single wavelet) as coefficients:
 * signals[e][s] = {re, im} over time. One frequency, nTimes = signal length.
 */
export function analyticCoefs(signals: { re: ArrayLike<number>; im: ArrayLike<number> }[][], freq = NaN): SpectralCoefs {
  const nEpochs = signals.length;
  const nSignals = signals[0].length;
  const nT = signals[0][0].re.length;
  const re = new Float64Array(nEpochs * nSignals * nT);
  const im = new Float64Array(re.length);
  for (let e = 0; e < nEpochs; e++)
    for (let s = 0; s < nSignals; s++) {
      const base = (e * nSignals + s) * nT;
      for (let t = 0; t < nT; t++) {
        re[base + t] = signals[e][s].re[t];
        im[base + t] = signals[e][s].im[t];
      }
    }
  return { mode: 'morlet', nEpochs, nSignals, nTapers: 1, nFreqs: 1, nTimes: nT, freqs: [freq], weights: new Float64Array([1]), re, im };
}

/** Per-epoch cross-spectrum S_ij and auto-spectra S_ii, S_jj. */
export function pairSpectra(c: SpectralCoefs, i: number, j: number): PairSpectra {
  const { nEpochs, nSignals, nTapers, nFreqs, nTimes, weights } = c;
  const cell = nFreqs * nTimes;
  const sxyRe = new Float64Array(nEpochs * cell);
  const sxyIm = new Float64Array(sxyRe.length);
  const sxx = new Float64Array(sxyRe.length);
  const syy = new Float64Array(sxyRe.length);
  let wsum = 0;
  for (let k = 0; k < nTapers; k++) wsum += weights[k];
  for (let e = 0; e < nEpochs; e++) {
    for (let k = 0; k < nTapers; k++) {
      const w = weights[k] / wsum;
      const bi = ((e * nSignals + i) * nTapers + k) * cell;
      const bj = ((e * nSignals + j) * nTapers + k) * cell;
      const o = e * cell;
      for (let q = 0; q < cell; q++) {
        const ar = c.re[bi + q];
        const ai = c.im[bi + q];
        const br = c.re[bj + q];
        const bim = c.im[bj + q];
        sxyRe[o + q] += w * (ar * br + ai * bim);
        sxyIm[o + q] += w * (ai * br - ar * bim);
        sxx[o + q] += w * (ar * ar + ai * ai);
        syy[o + q] += w * (br * br + bim * bim);
      }
    }
  }
  return { nEpochs, nFreqs, nTimes, sxyRe, sxyIm, sxx, syy };
}

/**
 * One connectivity value per (frequency, time) cell from per-epoch spectra.
 * Returns Float64Array of length nFreqs × nTimes (index f * nTimes + t).
 */
export function connFromPair(p: PairSpectra, method: ConnMethod): Float64Array {
  const cell = p.nFreqs * p.nTimes;
  const out = new Float64Array(cell);
  for (let q = 0; q < cell; q++) out[q] = connCell(p, q, method);
  return out;
}

/** Complex coherency E[S_xy] / √(E[S_xx] E[S_yy]) per cell (mne-connectivity 'cohy'). */
export function coherencyFromPair(p: PairSpectra): { re: Float64Array; im: Float64Array } {
  const cell = p.nFreqs * p.nTimes;
  const re = new Float64Array(cell);
  const im = new Float64Array(cell);
  for (let q = 0; q < cell; q++) {
    let sr = 0;
    let si = 0;
    let px = 0;
    let py = 0;
    for (let e = 0; e < p.nEpochs; e++) {
      const o = e * cell + q;
      sr += p.sxyRe[o];
      si += p.sxyIm[o];
      px += p.sxx[o];
      py += p.syy[o];
    }
    const d = Math.sqrt(px * py) || 1;
    re[q] = sr / d;
    im[q] = si / d;
  }
  return { re, im };
}

function connCell(p: PairSpectra, q: number, method: ConnMethod): number {
  const n = p.nEpochs;
  const cell = p.nFreqs * p.nTimes;
  let a = 0; // general accumulators
  let b = 0;
  let c = 0;
  let d = 0;
  switch (method) {
    case 'coh':
    case 'imcoh':
    case 'lagged': {
      for (let e = 0; e < n; e++) {
        const o = e * cell + q;
        a += p.sxyRe[o];
        b += p.sxyIm[o];
        c += p.sxx[o];
        d += p.syy[o];
      }
      a /= n;
      b /= n;
      c /= n;
      d /= n;
      if (method === 'coh') return Math.hypot(a, b) / Math.sqrt(c * d);
      if (method === 'imcoh') return b / Math.sqrt(c * d);
      const den = c * d - a * a;
      return den > 0 ? (b * b) / den : 0;
    }
    case 'plv':
    case 'ciplv':
    case 'ppc': {
      for (let e = 0; e < n; e++) {
        const o = e * cell + q;
        const m = Math.hypot(p.sxyRe[o], p.sxyIm[o]);
        if (m > 0) {
          a += p.sxyRe[o] / m;
          b += p.sxyIm[o] / m;
        }
      }
      if (method === 'plv') return Math.hypot(a, b) / n;
      if (method === 'ppc') return (a * a + b * b - n) / (n * (n - 1));
      const realPlv = Math.max(-1, Math.min(1, a / n));
      const imagPlv = Math.abs(b) / n;
      return Math.abs(realPlv) === 1 ? 0 : imagPlv / Math.sqrt(1 - realPlv * realPlv);
    }
    case 'pli':
    case 'pli2_unbiased':
    case 'dpli': {
      for (let e = 0; e < n; e++) {
        const v = p.sxyIm[e * cell + q];
        a += Math.sign(v);
        b += v > 0 ? 1 : v === 0 ? 0.5 : 0;
      }
      if (method === 'pli') return Math.abs(a / n);
      if (method === 'dpli') return b / n;
      const m = a / n;
      return (n * m * m - 1) / (n - 1);
    }
    case 'wpli':
    case 'wpli2_debiased': {
      for (let e = 0; e < n; e++) {
        const v = p.sxyIm[e * cell + q];
        a += v;
        b += Math.abs(v);
        c += v * v;
      }
      if (method === 'wpli') return b > 0 ? Math.abs(a) / b : 0;
      const den = b * b - c;
      return den !== 0 ? (a * a - c) / den : 0;
    }
  }
}

export interface ConnResult {
  method: ConnMethod;
  /** Pairs [i, j] in the order given. */
  pairs: [number, number][];
  /** values[pair][f * nTimes + t] */
  values: Float64Array[];
  freqs: number[];
  nTimes: number;
}

/** All pairs i < j of n signals (mne-connectivity's default 'indices' = lower triangle). */
export function allPairs(n: number): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) out.push([i, j]);
  return out;
}

/** Several methods at once for the given pairs (default: all pairs i < j). */
export function spectralConnectivity(c: SpectralCoefs, methods: ConnMethod[], pairs: [number, number][] = allPairs(c.nSignals)): Record<string, ConnResult> {
  const res: Record<string, ConnResult> = {};
  for (const m of methods) res[m] = { method: m, pairs, values: [], freqs: c.freqs, nTimes: c.nTimes };
  for (const [i, j] of pairs) {
    const p = pairSpectra(c, i, j);
    for (const m of methods) res[m].values.push(connFromPair(p, m));
  }
  return res;
}

/** Mean of a ConnResult's values over a frequency band [f1, f2] (inclusive), per pair (and time). */
export function bandAverage(r: ConnResult, band: [number, number]): Float64Array[] {
  const fi = r.freqs.map((f, i) => (f >= band[0] && f <= band[1] ? i : -1)).filter((i) => i >= 0);
  return r.values.map((v) => {
    const out = new Float64Array(r.nTimes);
    for (const f of fi) for (let t = 0; t < r.nTimes; t++) out[t] += v[f * r.nTimes + t] / fi.length;
    return out;
  });
}

/**
 * Connectivity from n observations of a cross-spectrum (and auto-spectra), e.g. one value per
 * trial at one frequency in a simulation. Same formulas as connFromPair.
 */
export function connFromSamples(sxyRe: ArrayLike<number>, sxyIm: ArrayLike<number>, sxx: ArrayLike<number>, syy: ArrayLike<number>, method: ConnMethod): number {
  const n = sxyRe.length;
  const p: PairSpectra = {
    nEpochs: n,
    nFreqs: 1,
    nTimes: 1,
    sxyRe: Float64Array.from(sxyRe),
    sxyIm: Float64Array.from(sxyIm),
    sxx: Float64Array.from(sxx),
    syy: Float64Array.from(syy),
  };
  return connCell(p, 0, method);
}

/** Symmetric nSignals × nSignals matrix (row-major) from one value per pair; diagonal = diag. */
export function pairsToMatrix(n: number, pairs: [number, number][], vals: ArrayLike<number>, diag = NaN): Float64Array {
  const M = new Float64Array(n * n).fill(NaN);
  for (let i = 0; i < n; i++) M[i * n + i] = diag;
  pairs.forEach(([i, j], k) => {
    M[i * n + j] = vals[k];
    M[j * n + i] = vals[k];
  });
  return M;
}
