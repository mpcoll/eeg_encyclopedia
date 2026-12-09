/**
 * Power spectral density estimators matching MNE-Python 1.13:
 *   welch()       ≈ mne.time_frequency.psd_array_welch (scipy.signal.spectrogram underneath)
 *   periodogram() = welch() with one segment covering the whole signal
 *   multitaper()  ≈ mne.time_frequency.psd_array_multitaper(adaptive=False, normalization="full")
 * All return one-sided densities in (input unit)² / Hz.
 */
import { dpss } from './dpss';
import { fft, nextPow2 } from './fft';

export type WindowName = 'boxcar' | 'hann' | 'hamming' | 'blackman';

/** scipy.signal.get_window(name, n) (periodic, i.e. fftbins=True, as MNE uses it). */
export function getWindow(name: WindowName, n: number): Float64Array {
  const w = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const x = (2 * Math.PI * i) / n;
    w[i] =
      name === 'boxcar' ? 1
      : name === 'hann' ? 0.5 - 0.5 * Math.cos(x)
      : name === 'hamming' ? 0.54 - 0.46 * Math.cos(x)
      : 0.42 - 0.5 * Math.cos(x) + 0.08 * Math.cos(2 * x);
  }
  return w;
}

/* ---------- FFT of any length (radix-2 when possible, Bluestein otherwise) ---------- */

const chirpCache = new Map<number, { m: number; wr: Float64Array; wi: Float64Array; Br: Float64Array; Bi: Float64Array }>();

function chirp(n: number) {
  let c = chirpCache.get(n);
  if (!c) {
    const m = nextPow2(2 * n - 1);
    const wr = new Float64Array(n);
    const wi = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      const a = (Math.PI * ((k * k) % (2 * n))) / n; // k² mod 2n keeps the angle accurate
      wr[k] = Math.cos(a);
      wi[k] = -Math.sin(a);
    }
    const Br = new Float64Array(m);
    const Bi = new Float64Array(m);
    Br[0] = wr[0];
    Bi[0] = -wi[0];
    for (let k = 1; k < n; k++) {
      Br[k] = Br[m - k] = wr[k];
      Bi[k] = Bi[m - k] = -wi[k];
    }
    fft(Br, Bi);
    c = { m, wr, wi, Br, Bi };
    chirpCache.set(n, c);
  }
  return c;
}

/** Forward DFT of a complex signal of any length, in place. */
export function dft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  if (n <= 1) return;
  if (!(n & (n - 1))) {
    fft(re, im);
    return;
  }
  const { m, wr, wi, Br, Bi } = chirp(n);
  const Ar = new Float64Array(m);
  const Ai = new Float64Array(m);
  for (let k = 0; k < n; k++) {
    Ar[k] = re[k] * wr[k] - im[k] * wi[k];
    Ai[k] = re[k] * wi[k] + im[k] * wr[k];
  }
  fft(Ar, Ai);
  for (let k = 0; k < m; k++) {
    const r = Ar[k] * Br[k] - Ai[k] * Bi[k];
    Ai[k] = Ar[k] * Bi[k] + Ai[k] * Br[k];
    Ar[k] = r;
  }
  fft(Ar, Ai, true);
  for (let k = 0; k < n; k++) {
    const r = Ar[k] / m;
    const i = Ai[k] / m;
    re[k] = r * wr[k] - i * wi[k];
    im[k] = r * wi[k] + i * wr[k];
  }
}

/** |DFT|² of a real signal (zero-padded to nFft), bins 0 … floor(nFft/2). */
function powerSpectrum(x: ArrayLike<number>, nFft: number): Float64Array {
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  re.set(x as ArrayLike<number>);
  dft(re, im);
  const out = new Float64Array(Math.floor(nFft / 2) + 1);
  for (let k = 0; k < out.length; k++) out[k] = re[k] * re[k] + im[k] * im[k];
  return out;
}

export interface PSD {
  freqs: Float64Array;
  psd: Float64Array;
}

function crop(freqs: Float64Array, psd: Float64Array, fmin = 0, fmax = Infinity): PSD {
  const keep: number[] = [];
  freqs.forEach((f, i) => f >= fmin && f <= fmax && keep.push(i));
  return { freqs: Float64Array.from(keep, (i) => freqs[i]), psd: Float64Array.from(keep, (i) => psd[i]) };
}

/** Bias correction for the median of chi-square(2) values (scipy / MNE). */
export function medianBias(n: number): number {
  let b = 1;
  for (let i = 2; i <= n - 1; i += 2) b += 1 / (i + 1) - 1 / i;
  return b;
}

export interface WelchOptions {
  /** FFT length (default 256, as in MNE). Longer than the signal only if nPerSeg is given (zero-padding). */
  nFft?: number;
  /** Segment length (default nFft). */
  nPerSeg?: number;
  /** Overlap between segments in samples (default 0, as in MNE). */
  nOverlap?: number;
  window?: WindowName;
  average?: 'mean' | 'median';
  fmin?: number;
  fmax?: number;
}

/** Per-segment one-sided densities (what Welch averages), and the frequencies. */
export function welchSegments(x: ArrayLike<number>, sfreq: number, opts: WelchOptions = {}): { freqs: Float64Array; segments: Float64Array[] } {
  const n = x.length;
  // As in MNE: n_fft may exceed the signal (zero-padding) only when the segment length is given;
  // without it MNE raises an error, here n_fft is clipped to the signal length instead.
  const nFft = opts.nPerSeg === undefined ? Math.min(opts.nFft ?? 256, n) : (opts.nFft ?? 256);
  const nPerSeg = Math.min(opts.nPerSeg ?? nFft, nFft, n);
  const nOverlap = opts.nOverlap ?? 0;
  const step = Math.max(nPerSeg - nOverlap, 1);
  const w = getWindow(opts.window ?? 'hamming', nPerSeg);
  let s2 = 0;
  for (const v of w) s2 += v * v;
  const nBins = Math.floor(nFft / 2) + 1;
  const freqs = Float64Array.from({ length: nBins }, (_, k) => (k * sfreq) / nFft);
  const segments: Float64Array[] = [];
  const seg = new Float64Array(nPerSeg);
  for (let start = 0; start + nPerSeg <= n; start += step) {
    let mean = 0;
    for (let i = 0; i < nPerSeg; i++) mean += x[start + i];
    mean /= nPerSeg; // detrend="constant"
    for (let i = 0; i < nPerSeg; i++) seg[i] = (x[start + i] - mean) * w[i];
    const p = powerSpectrum(seg, nFft);
    const lastDoubled = nFft % 2 === 0 ? nBins - 1 : nBins; // Nyquist bin is not doubled
    for (let k = 0; k < nBins; k++) p[k] *= (k > 0 && k < lastDoubled ? 2 : 1) / (sfreq * s2);
    segments.push(p);
  }
  return { freqs, segments };
}

/** Welch's method: average of windowed, possibly overlapping segment periodograms. */
export function welch(x: ArrayLike<number>, sfreq: number, opts: WelchOptions = {}): PSD & { nSegments: number } {
  const { freqs, segments } = welchSegments(x, sfreq, opts);
  const nBins = freqs.length;
  const psd = new Float64Array(nBins);
  if (opts.average === 'median') {
    const col = new Float64Array(segments.length);
    const bias = medianBias(segments.length);
    for (let k = 0; k < nBins; k++) {
      segments.forEach((s, j) => (col[j] = s[k]));
      col.sort();
      const m = col.length;
      psd[k] = (m % 2 ? col[(m - 1) / 2] : 0.5 * (col[m / 2 - 1] + col[m / 2])) / bias;
    }
  } else {
    for (const s of segments) for (let k = 0; k < nBins; k++) psd[k] += s[k] / segments.length;
  }
  return { ...crop(freqs, psd, opts.fmin, opts.fmax), nSegments: segments.length };
}

/** Periodogram of the whole signal (one segment), with an optional window. */
export function periodogram(x: ArrayLike<number>, sfreq: number, opts: { window?: WindowName; nFft?: number; fmin?: number; fmax?: number } = {}): PSD {
  const nFft = Math.max(opts.nFft ?? x.length, x.length);
  return welch(x, sfreq, { nFft, nPerSeg: x.length, window: opts.window ?? 'boxcar', fmin: opts.fmin, fmax: opts.fmax });
}

export interface MultitaperOptions {
  /** Full frequency bandwidth in Hz (MNE's `bandwidth`); default gives time-half-bandwidth NW = 4. */
  bandwidth?: number;
  /** Keep only tapers with concentration > 0.9 (MNE's default). */
  lowBias?: boolean;
  fmin?: number;
  fmax?: number;
}

/** Number of tapers, NW and their concentrations for a signal of n samples. */
export function multitaperParams(n: number, sfreq: number, bandwidth?: number, lowBias = true) {
  const halfNbw = bandwidth !== undefined ? (bandwidth * n) / (2 * sfreq) : 4;
  const kMax = Math.max(1, Math.floor(2 * halfNbw));
  const { tapers, ratios } = dpss(n, halfNbw, kMax, false);
  const keep = ratios.map((r, i) => i).filter((i) => !lowBias || ratios[i] > 0.9);
  const idx = keep.length ? keep : [0];
  return { halfNbw, tapers: idx.map((i) => tapers[i]), ratios: idx.map((i) => ratios[i]), bandwidthHz: (2 * halfNbw * sfreq) / n };
}

/** Multitaper PSD: eigenvalue-weighted average of DPSS-tapered periodograms (non-adaptive). */
export function multitaper(x: ArrayLike<number>, sfreq: number, opts: MultitaperOptions = {}): PSD & { nTapers: number; bandwidthHz: number } {
  const n = x.length;
  const { tapers, ratios, bandwidthHz } = multitaperParams(n, sfreq, opts.bandwidth, opts.lowBias ?? true);
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  const nBins = Math.floor(n / 2) + 1;
  const psd = new Float64Array(nBins);
  const seg = new Float64Array(n);
  let wsum = 0;
  tapers.forEach((t, k) => {
    for (let i = 0; i < n; i++) seg[i] = (x[i] - mean) * t[i];
    const p = powerSpectrum(seg, n);
    for (let b = 0; b < nBins; b++) psd[b] += ratios[k] * p[b];
    wsum += ratios[k];
  });
  for (let b = 0; b < nBins; b++) {
    const edge = b === 0 || (n % 2 === 0 && b === nBins - 1);
    psd[b] *= (edge ? 1 : 2) / (wsum * sfreq);
  }
  const freqs = Float64Array.from({ length: nBins }, (_, k) => (k * sfreq) / n);
  return { ...crop(freqs, psd, opts.fmin, opts.fmax), nTapers: tapers.length, bandwidthHz };
}

/** Mean PSD in a band [f1, f2] (inclusive), the usual "band power" in (unit)²/Hz. */
export function bandMean(freqs: ArrayLike<number>, psd: ArrayLike<number>, band: [number, number]): number {
  let s = 0;
  let c = 0;
  for (let i = 0; i < freqs.length; i++) if (freqs[i] >= band[0] && freqs[i] <= band[1]) (s += psd[i]), c++;
  return c ? s / c : NaN;
}
