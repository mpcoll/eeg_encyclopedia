/**
 * Simulated continuous-speech experiments for the TRF demos. Nothing here is recorded data: a
 * speech-like amplitude envelope (syllable-sized bumps at about 4 per second, grouped into words
 * and phrases with pauses) drives the 'EEG' through a known temporal response function, and pink
 * background noise is added at a chosen signal-to-noise ratio.
 */
import { gaussian, rng } from './random';
import { colouredNoise } from './simulate';
import type { TrfTrial } from './trf';
import type { Vec3 } from './sphereEEG';

/** Speech-like amplitude envelope (arbitrary units, ≥ 0), sampled at fs. */
export function speechEnvelope(nSamples: number, fs: number, rand: () => number): Float64Array {
  const env = new Float64Array(nSamples);
  let t = 0.1 * rand();
  while (t < nSamples / fs) {
    const nSyll = 1 + Math.floor(rand() * 4); // a word of 1-4 syllables
    for (let k = 0; k < nSyll; k++) {
      const d = 0.12 + 0.18 * rand(); // syllable duration (s)
      const a = 0.4 + 0.6 * rand();
      const i0 = Math.round(t * fs);
      const nd = Math.max(2, Math.round(d * fs));
      for (let i = 0; i < nd && i0 + i < nSamples; i++) {
        // fast rise, slower decay
        const u = i / nd;
        const shape = Math.sin(Math.PI * Math.pow(u, 0.7)) ** 2;
        env[i0 + i] += a * shape;
      }
      t += d + 0.06 * rand();
    }
    t += rand() < 0.3 ? 0.15 + 0.35 * rand() : 0.03 + 0.05 * rand(); // phrase break or word gap
  }
  for (let i = 0; i < nSamples; i++) env[i] = Math.pow(env[i] + 0.02, 0.6);
  return env;
}

/** The true TRF used by the simulations: P1-N1-P2-like deflections (arbitrary units). */
export function trueKernel(timesS: ArrayLike<number>): Float64Array {
  const g = (t: number, mu: number, sd: number) => Math.exp(-0.5 * ((t - mu) / sd) ** 2);
  return Float64Array.from(timesS, (t) => 0.6 * g(t, 0.05, 0.015) - 1.0 * g(t, 0.1, 0.022) + 0.8 * g(t, 0.19, 0.035));
}

/** Causal convolution of x with the kernel sampled at lags 0 … (k.length − 1)/fs. */
export function convolveCausal(x: Float64Array, k: Float64Array): Float64Array {
  const y = new Float64Array(x.length);
  for (let t = 0; t < x.length; t++) {
    let s = 0;
    const m = Math.min(k.length, t + 1);
    for (let j = 0; j < m; j++) s += k[j] * x[t - j];
    y[t] = s;
  }
  return y;
}

function zscore(x: Float64Array): Float64Array {
  let m = 0;
  for (const v of x) m += v;
  m /= x.length;
  let s = 0;
  for (const v of x) s += (v - m) ** 2;
  s = Math.sqrt(s / x.length) || 1;
  return Float64Array.from(x, (v) => (v - m) / s);
}

function rms(x: Float64Array): number {
  let s = 0;
  for (const v of x) s += v * v;
  return Math.sqrt(s / x.length);
}

export interface ForwardSim {
  trials: TrfTrial[];
  /** The neural (noise-free) part of each trial's response, z-scored with the response's scale. */
  clean: Float64Array[];
  /** Mean over trials of 1 / SD of the raw response: the true TRF in z-scored units is trueKernel · scale. */
  scale: number;
  fs: number;
}

/**
 * One-channel forward experiment: nTrials of trialSec seconds; the response is the envelope
 * convolved with trueKernel plus pink noise, at snrDb = 10·log10(signal power / noise power).
 * Envelope and response are z-scored per trial.
 */
export function simulateForward(opts: { nTrials: number; trialSec: number; fs: number; snrDb: number; seed: number }): ForwardSim {
  const { nTrials, trialSec, fs, snrDb, seed } = opts;
  const rand = rng(seed);
  const randn = gaussian(rand);
  const n = Math.round(trialSec * fs);
  const kt = Array.from({ length: Math.round(0.4 * fs) + 1 }, (_, i) => i / fs);
  const kern = trueKernel(kt);
  const trials: TrfTrial[] = [];
  const clean: Float64Array[] = [];
  let scale = 0;
  for (let i = 0; i < nTrials; i++) {
    const env = speechEnvelope(n, fs, rand);
    const sig = convolveCausal(zscore(env), kern);
    const noise = colouredNoise(n, 1, randn);
    const gain = (rms(sig) / (rms(noise) || 1)) / Math.pow(10, snrDb / 20);
    const y = new Float64Array(n);
    for (let t = 0; t < n; t++) y[t] = sig[t] + gain * noise[t];
    // z-score the response; scale the clean part identically
    let m = 0;
    for (const v of y) m += v;
    m /= n;
    let s = 0;
    for (const v of y) s += (v - m) ** 2;
    s = Math.sqrt(s / n) || 1;
    trials.push({ stimulus: [zscore(env)], response: [Float64Array.from(y, (v) => (v - m) / s)] });
    clean.push(Float64Array.from(sig, (v) => v / s));
    scale += 1 / s / nTrials;
  }
  return { trials, clean, scale, fs };
}

/** 16 scalp channels (MNE standard_1005 directions; +x right, +y front, +z up). */
export const SIM_CHANNELS: [string, Vec3][] = [
  ['Fp1', [-0.28805, 0.95411, -0.08187]],
  ['Fp2', [0.27233, 0.95867, -0.08232]],
  ['F7', [-0.76107, 0.63346, -0.1397]],
  ['F3', [-0.53526, 0.73079, 0.42361]],
  ['Fz', [-0.00669, 0.75806, 0.65215]],
  ['F4', [0.53085, 0.74239, 0.40873]],
  ['F8', [0.75419, 0.64092, -0.1429]],
  ['FCz', [-0.00616, 0.45297, 0.8915]],
  ['C3', [-0.72555, 0.05676, 0.68583]],
  ['Cz', [-0.00583, 0.0774, 0.99698]],
  ['C4', [0.72843, 0.06521, 0.68201]],
  ['P7', [-0.79099, -0.61019, -0.04462]],
  ['Pz', [-0.00631, -0.62188, 0.78309]],
  ['P8', [0.78754, -0.61456, -0.04583]],
  ['O1', [-0.3021, -0.9506, 0.07142]],
  ['O2', [0.28904, -0.95464, 0.07155]],
];

function unit(v: Vec3): Vec3 {
  const n = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / n, v[1] / n, v[2] / n];
}

/** Scalp topography of the speech-tracking source: broad, frontocentral maximum. */
export function speechTopography(): Float64Array {
  const c = unit([0, 0.35, 0.94]);
  return Float64Array.from(SIM_CHANNELS, ([, u]) => {
    const cos = u[0] * c[0] + u[1] * c[1] + u[2] * c[2];
    return Math.max(0, cos) ** 2;
  });
}

/** Scalp topography of the interfering source: frontal-pole maximum, like eye movements. */
export function ocularTopography(): Float64Array {
  const c = unit([0, 1, -0.1]);
  return Float64Array.from(SIM_CHANNELS, ([, u]) => {
    const cos = u[0] * c[0] + u[1] * c[1] + u[2] * c[2];
    return Math.max(0, cos) ** 4;
  });
}

export interface MultiSim {
  /** stimulus[0] = the attended (or only) envelope; stimulus[1] = the ignored one, when present. */
  trials: TrfTrial[];
  fs: number;
  channels: string[];
}

/**
 * Multichannel experiment for backward models: the attended envelope (and optionally an ignored
 * second talker, with gain ignoredGain) drive the speech source; an ocular-like interfering source
 * with slow, large fluctuations (interfDb above the speech source's power at the channel where it
 * is largest) and independent pink noise at each channel (snrDb relative to the speech signal's
 * mean power across channels) are added. Channels are z-scored per trial.
 */
export function simulateMulti(opts: {
  nTrials: number;
  trialSec: number;
  fs: number;
  snrDb: number;
  interfDb: number;
  seed: number;
  ignoredGain?: number;
}): MultiSim {
  const { nTrials, trialSec, fs, snrDb, interfDb, seed, ignoredGain } = opts;
  const rand = rng(seed);
  const randn = gaussian(rand);
  const n = Math.round(trialSec * fs);
  const kt = Array.from({ length: Math.round(0.4 * fs) + 1 }, (_, i) => i / fs);
  const kern = trueKernel(kt);
  const topoS = speechTopography();
  const topoN = ocularTopography();
  const nCh = SIM_CHANNELS.length;
  const trials: TrfTrial[] = [];
  for (let i = 0; i < nTrials; i++) {
    const envA = zscore(speechEnvelope(n, fs, rand));
    const envB = ignoredGain !== undefined ? zscore(speechEnvelope(n, fs, rand)) : null;
    const src = convolveCausal(envA, kern);
    if (envB) {
      const sb = convolveCausal(envB, kern);
      for (let t = 0; t < n; t++) src[t] += (ignoredGain as number) * sb[t];
    }
    const srcRms = rms(src);
    const interf = colouredNoise(n, 2, randn);
    const iGain = (srcRms / (rms(interf) || 1)) * Math.pow(10, interfDb / 20);
    const resp: Float64Array[] = [];
    let sigPow = 0;
    for (let c = 0; c < nCh; c++) sigPow += (topoS[c] * srcRms) ** 2 / nCh;
    const nGainBase = Math.sqrt(sigPow) / Math.pow(10, snrDb / 20);
    for (let c = 0; c < nCh; c++) {
      const noise = colouredNoise(n, 1, randn);
      const ng = nGainBase / (rms(noise) || 1);
      const y = new Float64Array(n);
      for (let t = 0; t < n; t++) y[t] = topoS[c] * src[t] + topoN[c] * iGain * interf[t] + ng * noise[t];
      resp.push(zscore(y));
    }
    trials.push({ stimulus: envB ? [envA, envB] : [envA], response: resp });
  }
  return { trials, fs, channels: SIM_CHANNELS.map(([nm]) => nm) };
}

/** Modulation spectrum peak (Hz) of an envelope, for checking the simulation (Welch-free, crude). */
export function envelopeRate(env: Float64Array, fs: number): number {
  const x = zscore(env);
  let best = 0;
  let bestF = 0;
  for (let f = 0.5; f <= 12; f += 0.25) {
    let re = 0;
    let im = 0;
    for (let t = 0; t < x.length; t++) {
      re += x[t] * Math.cos((2 * Math.PI * f * t) / fs);
      im -= x[t] * Math.sin((2 * Math.PI * f * t) / fs);
    }
    const p = re * re + im * im;
    if (p > best) {
      best = p;
      bestF = f;
    }
  }
  return bestF;
}
