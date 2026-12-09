/**
 * Complex Morlet wavelets, matching mne.time_frequency.morlet:
 *   w(t) = exp(i·2πft) · exp(−t² / 2σt²),   σt = nCycles / (2πf)
 * sampled on t ∈ [−5σt, 5σt] with a sample at exactly t = 0.
 */

export type WaveletNorm =
  /** MNE's convention: unit energy for the real part (‖w‖ = √2). */
  | 'mne'
  /** Amplitude convention: a sinusoid of amplitude A at f gives |output| ≈ A. */
  | 'amplitude';

export interface Morlet {
  re: Float64Array;
  im: Float64Array;
  /** Gaussian envelope (unnormalized, peak 1). */
  envelope: Float64Array;
  t: Float64Array;
  sigmaT: number;
}

/** Temporal standard deviation of the Gaussian envelope (s). */
export const sigmaT = (freq: number, nCycles: number) => nCycles / (2 * Math.PI * freq);
/** Spectral standard deviation (Hz). */
export const sigmaF = (freq: number, nCycles: number) => freq / nCycles;

const FWHM_FACTOR = 2 * Math.sqrt(2 * Math.LN2); // ≈ 2.3548

/** Full width at half maximum of the wavelet's envelope in time (s). Same as mne.time_frequency.fwhm. */
export const fwhmTime = (freq: number, nCycles: number) => FWHM_FACTOR * sigmaT(freq, nCycles);
/** Full width at half maximum of the wavelet's frequency response (Hz). */
export const fwhmFreq = (freq: number, nCycles: number) => FWHM_FACTOR * sigmaF(freq, nCycles);

/**
 * @param zeroMean Subtract the small DC offset of the oscillation (MNE's `zero_mean`), which matters
 *   only for very few cycles. mne.time_frequency.morlet defaults to false; tfr_array_morlet and
 *   Epochs.compute_tfr (which uses it) default to true since MNE 1.8.
 */
export function morlet(sfreq: number, freq: number, nCycles: number, norm: WaveletNorm = 'mne', zeroMean = false): Morlet {
  const st = sigmaT(freq, nCycles);
  // Same construction as MNE: np.arange(0, 5σ, 1/sfreq), mirrored.
  const half: number[] = [];
  for (let k = 0; k / sfreq < 5 * st; k++) half.push(k / sfreq);
  const n = 2 * half.length - 1;
  const t = new Float64Array(n);
  for (let k = 0; k < half.length; k++) {
    t[half.length - 1 - k] = -half[k];
    t[half.length - 1 + k] = half[k];
  }
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  const envelope = new Float64Array(n);
  const offset = zeroMean ? Math.exp(-2 * (Math.PI * freq * st) ** 2) : 0;
  for (let k = 0; k < n; k++) {
    const g = Math.exp(-(t[k] * t[k]) / (2 * st * st));
    envelope[k] = g;
    re[k] = g * (Math.cos(2 * Math.PI * freq * t[k]) - offset);
    im[k] = g * Math.sin(2 * Math.PI * freq * t[k]);
  }
  let scale: number;
  if (norm === 'mne') {
    let energy = 0;
    for (let k = 0; k < n; k++) energy += re[k] * re[k] + im[k] * im[k];
    scale = 1 / (Math.sqrt(0.5) * Math.sqrt(energy));
  } else {
    let sum = 0;
    for (let k = 0; k < n; k++) sum += envelope[k];
    scale = 2 / sum;
  }
  for (let k = 0; k < n; k++) {
    re[k] *= scale;
    im[k] *= scale;
  }
  return { re, im, envelope, t, sigmaT: st };
}

/** Frequency response magnitude of a Morlet wavelet (amplitude norm), evaluated analytically. */
export function morletResponse(freq: number, nCycles: number, f: number): number {
  const sf = sigmaF(freq, nCycles);
  return Math.exp(-((f - freq) ** 2) / (2 * sf * sf));
}

/** Common n_cycles strategies. */
export type CyclesSpec =
  | { mode: 'fixed'; n: number }
  /** n = f / divisor (e.g. MNE examples' freqs / 2): constant time and frequency resolution. */
  | { mode: 'proportional'; divisor: number }
  /** n increases log-linearly from nMin at the lowest to nMax at the highest frequency. */
  | { mode: 'ramp'; nMin: number; nMax: number };

export function nCyclesFor(spec: CyclesSpec, freqs: ArrayLike<number>): number[] {
  const fs = Array.from(freqs);
  switch (spec.mode) {
    case 'fixed':
      return fs.map(() => spec.n);
    case 'proportional':
      return fs.map((f) => f / spec.divisor);
    case 'ramp': {
      const lo = Math.log(fs[0]);
      const hi = Math.log(fs[fs.length - 1]);
      return fs.map((f) => {
        const a = hi === lo ? 0 : (Math.log(f) - lo) / (hi - lo);
        return Math.exp(Math.log(spec.nMin) + a * (Math.log(spec.nMax) - Math.log(spec.nMin)));
      });
    }
  }
}

/** Frequencies from fmin to fmax, linearly or logarithmically spaced. */
export function frequencies(fmin: number, fmax: number, n: number, spacing: 'linear' | 'log' = 'log'): number[] {
  if (n === 1) return [fmin];
  return Array.from({ length: n }, (_, i) =>
    spacing === 'log'
      ? Math.exp(Math.log(fmin) + (i / (n - 1)) * (Math.log(fmax) - Math.log(fmin)))
      : fmin + (i / (n - 1)) * (fmax - fmin),
  );
}
