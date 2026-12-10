/**
 * Simulation shared by the demos of the "Measuring ERPs" page (prefix EM): a parietal ERP with an
 * N1, a P2 and a P3, and averages of N trials with temporally correlated AR(1) noise.
 * Mirrored in Python by code/erpMeasurement.ts (SIM_PY).
 */
import { ar1Noise, baselineCorrect, gaussBump } from '../../../lib/dsp/erpMeasures';

export const EM_SFREQ = 250;
export const EM_TMIN = -0.2;
export const EM_NT = 251; // -0.2 ... 0.8 s
export const EM_TIMES = Float64Array.from({ length: EM_NT }, (_, i) => EM_TMIN + i / EM_SFREQ);
export const EM_MS = Array.from(EM_TIMES, (t) => Math.round(t * 1000));
/** AR(1) coefficient of the noise at 250 Hz (correlation falls to 1/e after about 40 ms). */
export const EM_AR = 0.9;

export interface Component {
  amp: number;
  lat: number; // s
  sd: number; // s
}
export const EM_COMPONENTS: Record<'N1' | 'P2' | 'P3', Component> = {
  N1: { amp: -4, lat: 0.1, sd: 0.02 },
  P2: { amp: 3, lat: 0.18, sd: 0.03 },
  P3: { amp: 8, lat: 0.45, sd: 0.08 },
};

/** Noise-free ERP, optionally with the P3 shifted by `p3Shift` s and scaled by `p3Scale`. */
export function emWaveform(p3Shift = 0, p3Scale = 1): Float64Array {
  const { N1, P2, P3 } = EM_COMPONENTS;
  const a = gaussBump(EM_TIMES, N1.amp, N1.lat, N1.sd);
  const b = gaussBump(EM_TIMES, P2.amp, P2.lat, P2.sd);
  const c = gaussBump(EM_TIMES, P3.amp * p3Scale, P3.lat + p3Shift, P3.sd);
  return Float64Array.from({ length: EM_NT }, (_, i) => a[i] + b[i] + c[i]);
}

/**
 * Average of nTrials trials = waveform + noise of SD noiseSd/√nTrials (the average of independent
 * AR(1) noise is AR(1) noise with a smaller SD), then baseline-corrected on −200 to 0 ms.
 */
export function emAverage(wave: ArrayLike<number>, nTrials: number, noiseSd: number, randn: () => number): Float64Array {
  const s = noiseSd / Math.sqrt(nTrials);
  const n = ar1Noise(EM_NT, EM_AR, randn);
  const out = Float64Array.from({ length: EM_NT }, (_, i) => wave[i] + s * n[i]);
  return baselineCorrect(out, EM_TIMES, EM_TMIN, 0);
}
