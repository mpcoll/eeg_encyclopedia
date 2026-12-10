/**
 * Sampling, aliasing, downsampling and quantization helpers for the "Digital signal basics" page.
 */
import { dft } from './spectrum';

/**
 * The frequency a sinusoid of frequency f appears at after sampling at fs: f − k·fs with k the
 * nearest integer to f/fs, i.e. a value in [−fs/2, fs/2]. A negative value means the samples are
 * those of a sinusoid at |value| with its phase reversed.
 */
export function signedAlias(f: number, fs: number): number {
  const a = f - Math.round(f / fs) * fs;
  // At exactly fs/2, report +fs/2 rather than −fs/2.
  return Math.abs(a + fs / 2) < 1e-9 ? fs / 2 : a;
}

/** The apparent (folded) frequency of a sinusoid at f sampled at fs, between 0 and fs/2. */
export const aliasFrequency = (f: number, fs: number) => Math.abs(signedAlias(f, fs));

/** Inverse DFT of any length, in place (scaled by 1/n). */
function idft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let k = 0; k < n; k++) im[k] = -im[k];
  dft(re, im);
  for (let k = 0; k < n; k++) {
    re[k] /= n;
    im[k] = -im[k] / n;
  }
}

/**
 * Ideal (brick-wall) low-pass by zeroing DFT bins above `cutoff`. Like MNE's FFT-based resampling,
 * it treats the signal as periodic. A bin exactly at the cutoff is kept at half weight.
 */
export function fftLowpass(x: ArrayLike<number>, sfreq: number, cutoff: number): Float64Array {
  const n = x.length;
  const re = Float64Array.from(x);
  const im = new Float64Array(n);
  dft(re, im);
  for (let k = 0; k < n; k++) {
    const f = (Math.min(k, n - k) * sfreq) / n;
    const g = f > cutoff + 1e-9 ? 0 : Math.abs(f - cutoff) <= 1e-9 ? 0.5 : 1;
    re[k] *= g;
    im[k] *= g;
  }
  idft(re, im);
  return re;
}

/**
 * Downsample by an integer factor. With `antiAlias`, the signal is first low-passed at the new
 * Nyquist frequency (FFT method, as raw.resample() in MNE does); without it, every factor-th
 * sample is simply kept (as epochs.decimate() or the decim parameter of mne.Epochs do).
 */
export function downsample(x: ArrayLike<number>, sfreq: number, factor: number, antiAlias: boolean): Float64Array {
  const y = antiAlias ? fftLowpass(x, sfreq, sfreq / factor / 2) : Float64Array.from(x);
  const out = new Float64Array(Math.floor((y.length - 1) / factor) + 1);
  for (let i = 0; i < out.length; i++) out[i] = y[i * factor];
  return out;
}

export interface QuantizeResult {
  y: Float64Array;
  /** Fraction of samples outside the converter's input range (saturated). */
  clipped: number;
}

/**
 * Mid-tread quantizer of an ADC with `bits` bits spanning ±range: codes from −2^(bits−1) to
 * 2^(bits−1) − 1, step (LSB) = 2·range / 2^bits. Values outside the range saturate at the end codes.
 */
export function quantize(x: ArrayLike<number>, bits: number, range: number): QuantizeResult {
  const lsb = lsbSize(bits, range);
  const lo = -(2 ** (bits - 1));
  const hi = 2 ** (bits - 1) - 1;
  const y = new Float64Array(x.length);
  let nClip = 0;
  for (let i = 0; i < x.length; i++) {
    const code = Math.round(x[i] / lsb);
    if (code < lo || code > hi) nClip++;
    y[i] = Math.min(hi, Math.max(lo, code)) * lsb;
  }
  return { y, clipped: x.length ? nClip / x.length : 0 };
}

/** Size of one quantization step for an ADC with `bits` bits spanning ±range. */
export const lsbSize = (bits: number, range: number) => (2 * range) / 2 ** bits;

/**
 * Whittaker–Shannon reconstruction: the band-limited signal through the samples x[n] taken at
 * times t0 + n/fs, evaluated at the times in `t` (a finite sum, so it is exact only far from the
 * ends of the sampled stretch).
 */
export function sincReconstruct(x: ArrayLike<number>, t0: number, fs: number, t: ArrayLike<number>): Float64Array {
  const out = new Float64Array(t.length);
  for (let j = 0; j < t.length; j++) {
    let s = 0;
    for (let n = 0; n < x.length; n++) {
      const u = (t[j] - t0) * fs - n;
      s += x[n] * (Math.abs(u) < 1e-12 ? 1 : Math.sin(Math.PI * u) / (Math.PI * u));
    }
    out[j] = s;
  }
  return out;
}

/**
 * Gaussian noise of any length whose spectral amplitude follows gain(f) (f in Hz, both signs of
 * the DFT treated alike), scaled to the given RMS.
 */
export function shapedNoise(n: number, sfreq: number, gain: (f: number) => number, targetRms: number, randn: () => number): Float64Array {
  const re = Float64Array.from({ length: n }, () => randn());
  const im = new Float64Array(n);
  dft(re, im);
  for (let k = 0; k < n; k++) {
    const g = gain((Math.min(k, n - k) * sfreq) / n);
    re[k] *= g;
    im[k] *= g;
  }
  idft(re, im);
  const r = rms(re) || 1;
  for (let i = 0; i < n; i++) re[i] *= targetRms / r;
  return re;
}

/** Root mean square. */
export function rms(x: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return Math.sqrt(s / (x.length || 1));
}
