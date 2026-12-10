/**
 * Simulated single-participant averages for the compare-erp-measures demos: a P3-like Gaussian
 * component, an optional overlapping slow wave, trial-to-trial latency jitter and EEG-like noise
 * (1/f^β background plus a white component), baseline-corrected and optionally low-pass filtered.
 */
import { colouredNoise, timeVector } from '../../../lib/dsp/simulate';
import { fft, ifft } from '../../../lib/dsp/fft';

export const CMP_SFREQ = 250;
export const CMP_TIMES = timeVector(CMP_SFREQ, -0.2, 0.8);
export const N_T = CMP_TIMES.length;

/** Shape of the noise: 1/f^β background with this exponent, and this share of white-noise variance. */
export const NOISE_BETA = 1.5;
export const NOISE_WHITE = 0.2;

export interface CmpSimParams {
  /** P3 peak amplitude (µV), latency (s) and Gaussian SD (s). */
  amp: number;
  lat: number;
  width: number;
  /** Amplitude (µV) of a broad slow wave centred at 650 ms (SD 150 ms) that overlaps the P3. */
  slow: number;
  /** SD of the trial-to-trial latency jitter (s). */
  jitter: number;
  /** Number of trials in each average. */
  nTrials: number;
  /** Single-trial noise SD (µV). */
  noise: number;
  /** Low-pass cutoff of the averages (Hz), or 0 for none. */
  lowpass: number;
}

export const SLOW_LAT = 0.65;
export const SLOW_SD = 0.15;

const gauss = (t: number, mu: number, s: number) => Math.exp(-((t - mu) ** 2) / (2 * s * s));

/** The noise-free average: with Gaussian jitter, the expected P3 is a wider, lower Gaussian of the same area. */
export function expectedAverage(p: CmpSimParams, latShift = 0): Float64Array {
  const s = Math.sqrt(p.width ** 2 + p.jitter ** 2);
  const a = (p.amp * p.width) / s;
  const y = Float64Array.from(CMP_TIMES, (t) => a * gauss(t, p.lat + latShift, s) + p.slow * gauss(t, SLOW_LAT, SLOW_SD));
  return finish(y, p.lowpass);
}

/** Unit-variance EEG-like noise: a 1/f^β background plus white noise. */
export function eegNoise(randn: () => number): Float64Array {
  const c = colouredNoise(N_T, NOISE_BETA, randn);
  const a = Math.sqrt(1 - NOISE_WHITE);
  const b = Math.sqrt(NOISE_WHITE);
  for (let i = 0; i < N_T; i++) c[i] = a * c[i] + b * randn();
  return c;
}

/**
 * One participant's average of nTrials trials. The noise of an average of N independent trials has
 * the same distribution as one trial's noise divided by √N, so one realization is drawn and scaled.
 */
export function simulateAverage(p: CmpSimParams, randn: () => number, latShift = 0): Float64Array {
  const y = new Float64Array(N_T);
  if (p.jitter > 0) {
    for (let k = 0; k < p.nTrials; k++) {
      const lat = p.lat + latShift + p.jitter * randn();
      for (let i = 0; i < N_T; i++) y[i] += gauss(CMP_TIMES[i], lat, p.width);
    }
    for (let i = 0; i < N_T; i++) y[i] *= p.amp / p.nTrials;
  } else {
    for (let i = 0; i < N_T; i++) y[i] = p.amp * gauss(CMP_TIMES[i], p.lat + latShift, p.width);
  }
  const e = eegNoise(randn);
  const g = p.noise / Math.sqrt(p.nTrials);
  for (let i = 0; i < N_T; i++) y[i] += p.slow * gauss(CMP_TIMES[i], SLOW_LAT, SLOW_SD) + g * e[i];
  return finish(y, p.lowpass);
}

/** Baseline correction (−200 to 0 ms) and optional zero-phase low-pass. */
export function finish(y: Float64Array, lowpass: number): Float64Array {
  if (lowpass > 0) lowpassInPlace(y, lowpass);
  let b = 0;
  let nb = 0;
  for (let i = 0; i < N_T; i++)
    if (CMP_TIMES[i] <= 1e-9) {
      b += y[i];
      nb++;
    }
  b /= nb;
  for (let i = 0; i < N_T; i++) y[i] -= b;
  return y;
}

/**
 * Zero-phase low-pass with the magnitude response of a 4th-order Butterworth filter applied forward
 * and backward (|H|² = 1 / (1 + (f/fc)^8)), as filtfilt would give. The epoch is mirrored at both
 * ends before the FFT so that its edges do not wrap around.
 */
export function lowpassInPlace(y: Float64Array, fc: number, sfreq = CMP_SFREQ): void {
  const n = y.length;
  let nfft = 1;
  while (nfft < 2 * n) nfft *= 2;
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  const pad = Math.floor((nfft - n) / 2);
  for (let i = 0; i < nfft; i++) {
    let j = i - pad;
    if (j < 0) j = -j;
    if (j >= n) j = 2 * (n - 1) - j;
    re[i] = y[Math.max(0, Math.min(n - 1, j))];
  }
  fft(re, im);
  for (let k = 0; k < nfft; k++) {
    const f = (Math.min(k, nfft - k) * sfreq) / nfft;
    const g = 1 / (1 + (f / fc) ** 8);
    re[k] *= g;
    im[k] *= g;
  }
  ifft(re, im);
  for (let i = 0; i < n; i++) y[i] = re[i + pad];
}
