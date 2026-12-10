/**
 * Simulated signals for the preprocessing/ica demos. Kept in one place so that the MNE code panels
 * (code/ica.ts) can describe exactly the same recipe.
 */
import { gaussian, rng } from '../../../lib/dsp/random';

export const UNMIX_SFREQ = 100;
export const UNMIX_N = 2000; // 20 s

export type SourceKind = 'blink-alpha' | 'gaussian';

/**
 * Two sources: a sparse blink-like train (Gaussian bumps, 150 µV, about one every 2.5 s) and a
 * 10 Hz alpha rhythm whose amplitude waxes and wanes (20 µV), or two Gaussian noises with the same
 * variances. Seeded so the demo and its readouts are reproducible.
 */
export function unmixSources(kind: SourceKind, seed = 4): Float64Array[] {
  const n = UNMIX_N;
  const fs = UNMIX_SFREQ;
  const r = rng(seed);
  const g = gaussian(rng(seed + 100));
  const blink = new Float64Array(n);
  const alpha = new Float64Array(n);
  if (kind === 'gaussian') {
    for (let i = 0; i < n; i++) {
      blink[i] = 40 * g();
      alpha[i] = 14 * g();
    }
    return [blink, alpha];
  }
  // Blink onsets: exponential gaps with mean 2.5 s, at least 0.6 s apart.
  let t = 0.5 + r() * 1.5;
  while (t < n / fs - 0.3) {
    const amp = 150 * (0.8 + 0.4 * r());
    const c = t * fs;
    for (let i = Math.max(0, Math.floor(c - 30)); i < Math.min(n, Math.ceil(c + 30)); i++) blink[i] += amp * Math.exp(-((i - c) ** 2) / (2 * 6 ** 2));
    t += 0.6 + -Math.log(1 - r()) * 1.9;
  }
  const phi = r() * 2 * Math.PI;
  for (let i = 0; i < n; i++) {
    const tt = i / fs;
    const env = 0.6 + 0.4 * Math.sin(2 * Math.PI * 0.15 * tt + 1);
    alpha[i] = 20 * env * Math.sin(2 * Math.PI * 10 * tt + phi);
  }
  return [blink, alpha];
}

/** Two channels: X = A S + noise, with A = [[1, alphaFront], [blinkBack, 1]] (rows: Fp1, O1). */
export function unmixChannels(S: Float64Array[], blinkBack: number, alphaFront: number, noiseUv = 2, seed = 9): Float64Array[] {
  const g = gaussian(rng(seed));
  const A = [
    [1, alphaFront],
    [blinkBack, 1],
  ];
  return A.map((row) => Float64Array.from({ length: S[0].length }, (_, t) => row[0] * S[0][t] + row[1] * S[1][t] + noiseUv * g()));
}

/* ---------- Classic result: rejection vs regression vs ICA on blink-contaminated trials ---------- */

export const CL_SFREQ = 100;
export const CL_TMIN = -0.2;
export const CL_NT = 100; // −0.2 … 0.79 s
export const CL_EEG = ['Fp1', 'Fz', 'Cz', 'Pz', 'Oz'] as const;
/** Scalp patterns (gain of each source at VEOG, Fp1, Fz, Cz, Pz, Oz). */
export const CL_BLINK_PATTERN = [1.0, 0.8, 0.45, 0.2, 0.08, 0.03];
export const CL_P3_PATTERN_EEG = [0.2, 0.45, 0.8, 1.0, 0.6];
export const CL_ALPHA_PATTERN = [0.02, 0.1, 0.3, 0.6, 0.9, 1.0];
export const CL_THETA_PATTERN = [0.1, 0.5, 1.0, 0.7, 0.3, 0.1];
/** Independent noise at each electrode (µV): small, because most background EEG is spatially correlated. */
/** A central 20 Hz beta rhythm. */
export const CL_BETA_PATTERN = [0, 0.05, 0.4, 1.0, 0.5, 0.15];
export const CL_SENSOR_NOISE = 1.5;

export interface ClassicParams {
  nTrials: number;
  blinkRate: number; // fraction of trials with a blink
  timeLocked: boolean; // blinks 300–500 ms after the stimulus, or anywhere in the epoch
  brainAtEog: number; // P3 gain at the VEOG electrode
  seed: number;
}

/** P3 waveform (µV at Pz): Gaussian peaking at 450 ms, SD 110 ms, 10 µV. */
export function clP3(t: number): number {
  return 10 * Math.exp(-((t - 0.45) ** 2) / (2 * 0.11 ** 2));
}

/**
 * Trials × channels × time, channels = [VEOG, Fp1, Fz, Cz, Pz, Oz]: the P3, blinks (120–180 µV at
 * VEOG, SD 50 ms), a posterior 10 Hz alpha and a fronto-central 6 Hz theta and a central 20 Hz
 * beta rhythm with random phases and amplitudes, and a little independent noise per electrode.
 */
export function clSimulate(p: ClassicParams): { data: Float64Array[][]; blinkTrial: boolean[]; times: number[] } {
  const r = rng(p.seed);
  const g = gaussian(rng(p.seed + 1000));
  const times = Array.from({ length: CL_NT }, (_, i) => CL_TMIN + i / CL_SFREQ);
  const p3Pattern = [p.brainAtEog, ...CL_P3_PATTERN_EEG];
  const data: Float64Array[][] = [];
  const blinkTrial: boolean[] = [];
  for (let k = 0; k < p.nTrials; k++) {
    const hasBlink = r() < p.blinkRate;
    blinkTrial.push(hasBlink);
    const bt = p.timeLocked ? 0.3 + 0.2 * r() : CL_TMIN - 0.15 + 1.3 * r();
    const bamp = 120 + 60 * r();
    const aph = 2 * Math.PI * r();
    const aamp = 6 * (0.5 + r());
    const tph = 2 * Math.PI * r();
    const tamp = 5 * (0.5 + r());
    const bph = 2 * Math.PI * r();
    const bamp2 = 3 * (0.5 + r());
    const trial = Array.from({ length: 6 }, () => new Float64Array(CL_NT));
    for (let i = 0; i < CL_NT; i++) {
      const t = times[i];
      const p3 = clP3(t);
      const blink = hasBlink ? bamp * Math.exp(-((t - bt) ** 2) / (2 * 0.05 ** 2)) : 0;
      const alpha = aamp * Math.sin(2 * Math.PI * 10 * t + aph);
      const theta = tamp * Math.sin(2 * Math.PI * 6 * t + tph);
      const beta = bamp2 * Math.sin(2 * Math.PI * 20 * t + bph);
      for (let c = 0; c < 6; c++)
        trial[c][i] = p3Pattern[c] * p3 + CL_BLINK_PATTERN[c] * blink + CL_ALPHA_PATTERN[c] * alpha + CL_THETA_PATTERN[c] * theta + CL_BETA_PATTERN[c] * beta + CL_SENSOR_NOISE * g();
    }
    data.push(trial);
  }
  return { data, blinkTrial, times };
}
