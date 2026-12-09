/**
 * Simulated EEG-like trials with known ground truth, for demos.
 * Signal = sum of oscillatory bursts + 1/f ("pink") background noise.
 */
import { fft, ifft, nextPow2 } from './fft';
import { gaussian, rng } from './random';

export interface Burst {
  freq: number; // Hz
  /** Centre time of the burst (s). */
  center: number;
  /** Full width at half maximum of the burst's Gaussian envelope (s). */
  fwhm: number;
  amplitude: number;
  /** Same phase on every trial (evoked) vs random phase (induced). */
  phaseLocked?: boolean;
  /** Trial-to-trial jitter of the centre time (s, SD). */
  jitter?: number;
}

export interface SimOptions {
  sfreq: number;
  tmin: number;
  tmax: number;
  nTrials: number;
  bursts: Burst[];
  /** SD of the pink noise background. */
  noise: number;
  /** Exponent of the 1/f^β power spectrum (β = 1 for pink noise, 0 for white). */
  noiseExponent?: number;
  seed?: number;
}

export function timeVector(sfreq: number, tmin: number, tmax: number): Float64Array {
  const n = Math.round((tmax - tmin) * sfreq) + 1;
  return Float64Array.from({ length: n }, (_, i) => tmin + i / sfreq);
}

/** Coloured noise with a 1/f^β power spectrum, unit variance. */
export function colouredNoise(n: number, beta: number, randn: () => number): Float64Array {
  const nfft = nextPow2(n);
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  for (let i = 0; i < nfft; i++) re[i] = randn();
  fft(re, im);
  for (let k = 0; k < nfft; k++) {
    const f = Math.min(k, nfft - k) || 1;
    const g = f ** (-beta / 2);
    re[k] *= g;
    im[k] *= g;
  }
  ifft(re, im);
  const out = re.slice(0, n);
  let mean = 0;
  for (const v of out) mean += v;
  mean /= n;
  let sd = 0;
  for (let i = 0; i < n; i++) {
    out[i] -= mean;
    sd += out[i] * out[i];
  }
  sd = Math.sqrt(sd / n) || 1;
  for (let i = 0; i < n; i++) out[i] /= sd;
  return out;
}

const FWHM_TO_SD = 1 / (2 * Math.sqrt(2 * Math.LN2));

export function simulateTrials(opts: SimOptions): { times: Float64Array; trials: Float64Array[] } {
  const { sfreq, tmin, tmax, nTrials, bursts, noise, noiseExponent = 1, seed = 1 } = opts;
  const times = timeVector(sfreq, tmin, tmax);
  const rand = rng(seed);
  const randn = gaussian(rand);
  const trials: Float64Array[] = [];
  for (let tr = 0; tr < nTrials; tr++) {
    const x = noise > 0 ? colouredNoise(times.length, noiseExponent, randn) : new Float64Array(times.length);
    if (noise > 0) for (let i = 0; i < x.length; i++) x[i] *= noise;
    for (const b of bursts) {
      const phase = b.phaseLocked ? 0 : rand() * 2 * Math.PI;
      const c = b.center + (b.jitter ? b.jitter * randn() : 0);
      const sd = b.fwhm * FWHM_TO_SD;
      for (let i = 0; i < times.length; i++) {
        const dt = times[i] - c;
        x[i] += b.amplitude * Math.exp(-(dt * dt) / (2 * sd * sd)) * Math.cos(2 * Math.PI * b.freq * dt + phase);
      }
    }
    trials.push(x);
  }
  return { times, trials };
}

/** Gaussian noise band-limited to [f1, f2] Hz (FFT mask), unit variance. */
export function bandNoise(n: number, sfreq: number, f1: number, f2: number, randn: () => number): Float64Array {
  const nfft = nextPow2(n);
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  for (let i = 0; i < nfft; i++) re[i] = randn();
  fft(re, im);
  for (let k = 0; k < nfft; k++) {
    const f = (Math.min(k, nfft - k) * sfreq) / nfft;
    if (f < f1 || f > f2) {
      re[k] = 0;
      im[k] = 0;
    }
  }
  ifft(re, im);
  const out = re.slice(0, n);
  let sd = 0;
  for (const v of out) sd += v * v;
  sd = Math.sqrt(sd / n) || 1;
  for (let i = 0; i < n; i++) out[i] /= sd;
  return out;
}

/** Analytic signal of a real signal via the FFT (no band-pass filter). */
export function analyticFFT(x: ArrayLike<number>): { re: Float64Array; im: Float64Array } {
  const n = x.length;
  const nfft = nextPow2(n);
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  re.set(x as ArrayLike<number>);
  fft(re, im);
  for (let k = 1; k < nfft / 2; k++) {
    re[k] *= 2;
    im[k] *= 2;
  }
  for (let k = nfft / 2 + 1; k < nfft; k++) {
    re[k] = 0;
    im[k] = 0;
  }
  ifft(re, im);
  return { re: re.slice(0, n), im: im.slice(0, n) };
}
