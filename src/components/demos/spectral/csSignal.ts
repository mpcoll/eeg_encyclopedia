/**
 * The simulated "EEG" of the compare-spectral demos: a sum of autoregressive processes with an
 * analytically known PSD (src/lib/dsp/arProcess.ts), sampled at 128 Hz so that 2–16 s are powers of two.
 *
 *   - two AR(1) processes (φ = 0.99 and 0.9): a steep aperiodic background, roughly 1/f² above a few Hz
 *   - an AR(2) resonance at 10 Hz (alpha) and a weaker one at 21 Hz (beta)
 *   - optionally a 4th-order Butterworth low-pass at 40 Hz (as applied before downsampling, or in many
 *     shared datasets), which makes the spectrum fall by about 45 dB between 40 and 60 Hz
 *   - white noise (amplifier noise) added after the filter
 */
import { ar2, arPSD, simulateAR, type ARSpec } from '../../../lib/dsp/arProcess';
import { gaussian, rng } from '../../../lib/dsp/random';

export const CS_SFREQ = 128;

/** scipy.signal.butter(4, 40, fs=128) */
const BUTTER_40 = {
  b: [0.1905044108, 0.7620176433, 1.143026465, 0.7620176433, 0.1905044108],
  a: [1, 0.9783687784, 0.7900857356, 0.2418821769, 0.0377338824],
};

export const CS_COMPONENTS = [
  { a: [0.99], sigma: 0.5 },
  { a: [0.9], sigma: 1.0 },
  { a: ar2(10, 0.985, CS_SFREQ), sigma: 0.35 },
  { a: ar2(21, 0.97, CS_SFREQ), sigma: 0.12 },
];

export function csSpec(steep: boolean): ARSpec {
  return steep
    ? { sfreq: CS_SFREQ, components: CS_COMPONENTS, filter: BUTTER_40, whiteSigma: 0.003 }
    : { sfreq: CS_SFREQ, components: CS_COMPONENTS, whiteSigma: 0.05 };
}

export const csTruth = (steep: boolean) => {
  const spec = csSpec(steep);
  return (f: number) => arPSD(spec, f);
};

/** R realizations of T seconds, reproducible from the seed. */
export function csRealizations(steep: boolean, seconds: number, R: number, seed: number): Float64Array[] {
  const spec = csSpec(steep);
  const randn = gaussian(rng(seed));
  const n = Math.round(seconds * CS_SFREQ);
  return Array.from({ length: R }, () => simulateAR(spec, n, randn, 1500));
}
