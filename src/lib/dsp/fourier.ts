/**
 * Fourier helpers for the "Fourier intuition" page: one-sided amplitude and phase spectra of a real
 * signal, rebuilding a signal from them, and phase-randomized surrogates. Conventions follow
 * numpy.fft.rfft: a component A·cos(2π f t + φ) that falls on a bin has amplitude A and phase φ.
 */
import { dft } from './spectrum';

export interface AmpPhase {
  freqs: Float64Array;
  /** One-sided amplitude: a sinusoid of amplitude A on a bin reads A (the mean reads as itself at 0 Hz). */
  amp: Float64Array;
  /** Phase in radians, relative to a cosine at t = 0. */
  phase: Float64Array;
}

/** Amplitude and phase spectra of a real signal (any length), bins k·sfreq/n for k = 0 … floor(n/2). */
export function ampPhase(x: ArrayLike<number>, sfreq: number): AmpPhase {
  const n = x.length;
  const re = Float64Array.from(x as ArrayLike<number>);
  const im = new Float64Array(n);
  dft(re, im);
  const nb = Math.floor(n / 2) + 1;
  const freqs = new Float64Array(nb);
  const amp = new Float64Array(nb);
  const phase = new Float64Array(nb);
  for (let k = 0; k < nb; k++) {
    freqs[k] = (k * sfreq) / n;
    const edge = k === 0 || (n % 2 === 0 && k === n / 2);
    amp[k] = (Math.hypot(re[k], im[k]) / n) * (edge ? 1 : 2);
    phase[k] = Math.atan2(im[k], re[k]);
  }
  return { freqs, amp, phase };
}

/** Real signal of length n with the given one-sided amplitudes and phases (inverse of ampPhase). */
export function fromAmpPhase(amp: ArrayLike<number>, phase: ArrayLike<number>, n: number): Float64Array {
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  const nb = Math.floor(n / 2) + 1;
  for (let k = 0; k < nb; k++) {
    const edge = k === 0 || (n % 2 === 0 && k === n / 2);
    const mag = (amp[k] * n) / (edge ? 1 : 2);
    re[k] = mag * Math.cos(phase[k]);
    im[k] = edge ? 0 : mag * Math.sin(phase[k]);
    if (!edge) {
      re[n - k] = re[k];
      im[n - k] = -im[k];
    }
  }
  // Inverse DFT via the forward transform: x = conj(DFT(conj(X))) / n.
  for (let k = 0; k < n; k++) im[k] = -im[k];
  dft(re, im);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = re[i] / n;
  return out;
}

/**
 * Phase-randomized surrogate: same amplitude spectrum, phases drawn uniformly at random
 * (the 0 Hz and Nyquist bins keep theirs, so the result stays real).
 */
export function phaseRandomize(x: ArrayLike<number>, rand: () => number): Float64Array {
  const n = x.length;
  const { amp, phase } = ampPhase(x, 1);
  const ph = Float64Array.from(phase);
  for (let k = 1; k < amp.length; k++) if (!(n % 2 === 0 && k === n / 2)) ph[k] = (rand() * 2 - 1) * Math.PI;
  return fromAmpPhase(amp, ph, n);
}

/**
 * Correlation of x with a cosine and a sine at frequency f (Hz): the Fourier coefficient at f.
 * Returns the amplitude and phase a sinusoid at f would need to match x best (exact on a bin).
 */
export function probe(x: ArrayLike<number>, sfreq: number, f: number) {
  const n = x.length;
  let c = 0;
  let s = 0;
  for (let i = 0; i < n; i++) {
    const w = 2 * Math.PI * f * (i / sfreq);
    c += x[i] * Math.cos(w);
    s += x[i] * Math.sin(w);
  }
  const k = f === 0 ? 1 : 2;
  const a = (k * c) / n; // cosine part
  const b = (-k * s) / n; // sine part, sign chosen so that atan2(b, a) is the cosine phase
  return { a, b, amp: Math.hypot(a, b), phase: Math.atan2(b, a) };
}
