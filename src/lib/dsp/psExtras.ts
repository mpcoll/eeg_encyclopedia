/** Helpers for the power-spectra page demos. */
import { dft, getWindow, type WindowName } from './spectrum';

/**
 * Windowed periodogram with zero-padding to nFft ≥ x.length, as scipy.signal.periodogram(x, fs,
 * window, nfft, scaling="density", detrend="constant") and MNE's psd_array_welch with
 * n_per_seg = len(x) and a larger n_fft.
 */
export function paddedPeriodogram(x: ArrayLike<number>, sfreq: number, window: WindowName, nFft: number) {
  const n = x.length;
  const w = getWindow(window, n);
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let s2 = 0;
  const re = new Float64Array(Math.max(nFft, n));
  const im = new Float64Array(re.length);
  for (let i = 0; i < n; i++) {
    re[i] = (x[i] - mean) * w[i];
    s2 += w[i] * w[i];
  }
  dft(re, im);
  const N = re.length;
  const nBins = Math.floor(N / 2) + 1;
  const psd = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) {
    const edge = k === 0 || (N % 2 === 0 && k === nBins - 1);
    psd[k] = ((edge ? 1 : 2) * (re[k] * re[k] + im[k] * im[k])) / (sfreq * s2);
  }
  return { freqs: Float64Array.from({ length: nBins }, (_, k) => (k * sfreq) / N), psd };
}

/**
 * Mean of the PSD over a half-open band [lo, hi) (lower edge included, upper edge excluded), as the
 * COBIDAS MEEG band definitions (e.g. alpha 8 to <13 Hz) imply. Pass includeHi for a closed upper edge
 * (e.g. beta 13 to 30 Hz).
 */
export function bandMeanHalfOpen(freqs: ArrayLike<number>, psd: ArrayLike<number>, band: [number, number], includeHi = false): number {
  let s = 0;
  let c = 0;
  for (let i = 0; i < freqs.length; i++) {
    const f = freqs[i];
    if (f >= band[0] && (includeHi ? f <= band[1] : f < band[1])) (s += psd[i]), c++;
  }
  return c ? s / c : NaN;
}

/** Sum of the PSD over [lo, hi) (or [lo, hi] with includeHi): proportional to band power for equally spaced bins. */
export function bandSum(freqs: ArrayLike<number>, psd: ArrayLike<number>, band: [number, number], includeHi = false): number {
  let s = 0;
  for (let i = 0; i < freqs.length; i++) {
    const f = freqs[i];
    if (f >= band[0] && (includeHi ? f <= band[1] : f < band[1])) s += psd[i];
  }
  return s;
}
