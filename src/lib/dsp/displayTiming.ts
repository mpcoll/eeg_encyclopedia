/**
 * Stimulus timing on a computer display, and photodiode verification.
 *
 *  - simulateDelays: the delay from the trigger to the light leaving the screen, trial by trial, for
 *    a frame-based display (vertical sync, top-to-bottom scan-out, a constant display lag).
 *  - visualErp / averageWithDelays: what those delays do to a trigger-locked average.
 *  - simulatePhotodiode / detectOnsets: a photodiode trace and threshold-based onset detection with
 *    a refractory period.
 */
import { gaussian, rng } from './random';

export type TriggerMode = 'beforeFlip' | 'afterFlip';

export interface ChainParams {
  /** Refresh rate (Hz). */
  refreshHz: number;
  /** When the trigger is sent: as the stimulus is drawn (before waiting for the flip), or when the flip returns. */
  trigger: TriggerMode;
  /** Constant delay of the display (input lag plus pixel response to the photodiode threshold), ms. */
  displayLagMs: number;
  /** Vertical position of the stimulus, 0 = top of the screen, 1 = bottom (scan-out takes one frame). */
  position: number;
  /** SD of the extra software/port latency of the trigger (ms; half-normal: triggers are only ever late). */
  triggerJitterMs: number;
  /** One extra frame added by the operating system's compositor (e.g. macOS 10.13 and later, Bridges et al. 2020). */
  extraFrame: boolean;
  /** Probability that a frame is dropped (the flip happens one refresh later). */
  dropProb: number;
}

/**
 * Trigger-to-light delays (ms) for nTrials trials. The request to show the stimulus falls at a random
 * phase of the refresh cycle and the flip happens at the next vertical blank.
 */
export function simulateDelays(p: ChainParams, nTrials: number, seed = 1): Float64Array {
  const rand = rng(seed);
  const g = gaussian(rand);
  const T = 1000 / p.refreshHz;
  const out = new Float64Array(nTrials);
  for (let i = 0; i < nTrials; i++) {
    const wait = rand() * T; // from the request to the next vertical blank
    const dropped = rand() < p.dropProb ? T : 0;
    const late = Math.abs(g()) * p.triggerJitterMs;
    const light = wait + dropped + (p.extraFrame ? T : 0) + p.position * T + p.displayLagMs; // after the request
    // beforeFlip: trigger at the request; afterFlip: trigger when the flip returns (after any dropped frame)
    const trig = p.trigger === 'beforeFlip' ? late : wait + dropped + late;
    out[i] = light - trig;
  }
  return out;
}

export function meanSd(x: ArrayLike<number>): { mean: number; sd: number } {
  let m = 0;
  for (let i = 0; i < x.length; i++) m += x[i];
  m /= x.length;
  let s = 0;
  for (let i = 0; i < x.length; i++) s += (x[i] - m) ** 2;
  return { mean: m, sd: Math.sqrt(s / Math.max(1, x.length - 1)) };
}

/** A schematic visual P1–N1 (µV) at time t (ms) after the light reaches the eye. */
export function visualErp(t: number): number {
  return 5 * Math.exp(-((t - 100) ** 2) / (2 * 15 ** 2)) - 6 * Math.exp(-((t - 165) ** 2) / (2 * 20 ** 2));
}

/** Trigger-locked average: mean over trials of the response shifted by (delay − shift). */
export function averageWithDelays(tMs: ArrayLike<number>, delays: ArrayLike<number>, shift = 0): Float64Array {
  const out = new Float64Array(tMs.length);
  for (let i = 0; i < delays.length; i++) {
    const d = delays[i] - shift;
    for (let k = 0; k < tMs.length; k++) out[k] += visualErp(tMs[k] - d);
  }
  for (let k = 0; k < tMs.length; k++) out[k] /= delays.length;
  return out;
}

/** Largest value of y within [lo, hi] (ms) and its latency. */
export function peakIn(tMs: ArrayLike<number>, y: ArrayLike<number>, lo: number, hi: number, sign = 1): { lat: number; amp: number } {
  let best = -Infinity;
  let lat = NaN;
  for (let k = 0; k < tMs.length; k++) {
    if (tMs[k] < lo || tMs[k] > hi) continue;
    if (sign * y[k] > best) {
      best = sign * y[k];
      lat = tMs[k];
    }
  }
  return { lat, amp: sign * best };
}

export interface PhotodiodeParams {
  fs: number;
  /** Trigger times (ms). */
  triggers: number[];
  /** Trigger-to-light delay of each trial (ms). */
  delays: ArrayLike<number>;
  /** How long the patch stays white (ms). */
  durationMs: number;
  /** Time constant of the pixel response (ms). */
  riseMs: number;
  /** Backlight PWM frequency (Hz) and depth (0 = steady backlight, 1 = fully off during the off phase). */
  pwmHz: number;
  pwmDepth: number;
  /** Additive noise SD (in units of the white level). */
  noise: number;
  /** Total length (ms). */
  lengthMs: number;
  seed?: number;
}

/** Luminance (0 = black, 1 = white) reached by a first-order pixel response to on/off steps. */
function pixel(t: number, on: number, off: number, tau: number): number {
  if (t < on) return 0;
  const up = tau > 0 ? 1 - Math.exp(-(t - on) / tau) : 1;
  if (t < off) return up;
  const atOff = tau > 0 ? 1 - Math.exp(-(off - on) / tau) : 1;
  return tau > 0 ? atOff * Math.exp(-(t - off) / tau) : 0;
}

/** A photodiode recording: black background with a 5% black level, a white patch at each stimulus. */
export function simulatePhotodiode(p: PhotodiodeParams): { x: Float64Array; tMs: Float64Array; onsets: number[] } {
  const n = Math.round((p.lengthMs / 1000) * p.fs);
  const x = new Float64Array(n);
  const tMs = new Float64Array(n);
  const g = gaussian(rng(p.seed ?? 3));
  const onsets = p.triggers.map((t, i) => t + p.delays[i]);
  for (let k = 0; k < n; k++) {
    const t = (k / p.fs) * 1000;
    tMs[k] = t;
    let lum = 0.05;
    for (const on of onsets) {
      if (t >= on && t < on + p.durationMs + 8 * p.riseMs) lum += 0.95 * pixel(t, on, on + p.durationMs, p.riseMs);
    }
    const phase = (t / 1000) * p.pwmHz;
    const pwm = p.pwmHz > 0 && phase - Math.floor(phase) >= 0.5 ? 1 - p.pwmDepth : 1;
    x[k] = lum * pwm + p.noise * g();
  }
  return { x, tMs, onsets };
}

/**
 * Rising threshold crossings: sample i is an onset when x[i-1] < thr <= x[i] and at least
 * refractory samples have passed since the previous onset.
 */
export function detectOnsets(x: ArrayLike<number>, thr: number, refractory: number): number[] {
  const out: number[] = [];
  let last = -Infinity;
  for (let i = 1; i < x.length; i++) {
    if (x[i - 1] < thr && x[i] >= thr && i - last >= refractory) {
      out.push(i);
      last = i;
    }
  }
  return out;
}

/** Percentile (linear interpolation, as numpy's default). */
export function percentile(x: ArrayLike<number>, q: number): number {
  const v = Array.from(x).sort((a, b) => a - b);
  const pos = (q / 100) * (v.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return v[lo] + (v[hi] - v[lo]) * (pos - lo);
}

/**
 * Match each trigger (sample index) to the first detected onset within [0, maxLag] samples after
 * it. Returns lags in samples (null where none) and the number of detections not matched.
 */
export function matchOnsets(triggers: number[], onsets: number[], maxLag: number): { lags: (number | null)[]; extra: number } {
  const used = new Set<number>();
  const lags = triggers.map((tr) => {
    const j = onsets.findIndex((o) => o >= tr && o - tr <= maxLag);
    if (j < 0) return null;
    used.add(j);
    return onsets[j] - tr;
  });
  return { lags, extra: onsets.length - used.size };
}
