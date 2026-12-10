/**
 * Simulated EEG with known artifacts, for the artifact-correction and compare-artifact-strategies
 * pages. The brain part (the "truth") is a sum of spatially smooth background sources plus a
 * stimulus-locked ERP (a frontal N2 and a parietal P3). Artifacts are added on top with fixed
 * scalp patterns: blinks (eyelid), vertical and horizontal saccades (corneo-retinal dipole),
 * and muscle bursts over the temples. EOG channels: VEOG (above − below the left eye) and HEOG
 * (left − right outer canthus). Optionally, part of the frontal brain signal leaks into the EOG
 * channels, as it does with real EOG electrodes.
 *
 * All patterns and amplitudes are illustrative, not fitted to data.
 */
import { MONTAGE64 } from '../foundations/montage64';
import { gaussian, rng } from '../../../lib/dsp/random';

export const AC_CHANNELS = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T7', 'C3', 'Cz', 'C4', 'T8', 'P7', 'P3', 'Pz', 'P4', 'P8', 'O1', 'O2'];
export const AC_SFREQ = 128;
export const AC_TMIN = -0.2;
export const AC_TMAX = 0.8;

const POS: Record<string, [number, number, number]> = Object.fromEntries(MONTAGE64.map((e) => [e.name, e.u]));
const norm = (v: number[]) => {
  const n = Math.hypot(...v);
  return v.map((x) => x / n) as [number, number, number];
};
const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
/** Angular distance (radians) between two unit vectors. */
const ang = (a: number[], b: number[]) => Math.acos(Math.max(-1, Math.min(1, dot(a, b))));

const EYES = norm([0, 0.92, -0.4]);

/** Scalp patterns (per µV of the source as seen in its EOG channel). */
export const PATTERNS = (() => {
  const blink: number[] = [];
  const vsac: number[] = [];
  const hsac: number[] = [];
  const muscleL: number[] = [];
  const muscleR: number[] = [];
  for (const ch of AC_CHANNELS) {
    const u = POS[ch];
    const d = ang(u, EYES);
    // Eyelid: steep frontal fall-off. Corneo-retinal (saccades): larger and broader.
    const e = Math.max(0, d - 0.44); // 0 at Fp1/Fp2
    blink.push(0.8 * Math.exp(-e / 0.7));
    vsac.push(0.95 * Math.exp(-e / 1.3));
    hsac.push(0.7 * -u[0] * Math.exp(-e / 0.8));
    muscleL.push(Math.exp(-ang(u, POS.T7) / 0.3));
    muscleR.push(Math.exp(-ang(u, POS.T8) / 0.3));
  }
  return { blink, vsac, hsac, muscleL, muscleR };
})();

export interface SimOptions {
  seed: number;
  durationSec: number;
  /** Spontaneous blinks per minute. */
  blinkRate: number;
  /** Fraction of trials followed by a blink 300–600 ms after the stimulus. */
  stimBlinks: number;
  /** Vertical and horizontal saccades per minute (each). */
  saccadeRate: number;
  /** Muscle bursts per minute. */
  muscleRate: number;
  /** Fraction of the frontal brain signal (mean of Fp1 and Fp2) that appears in VEOG. */
  leak: number;
}

export const DEFAULT_SIM: SimOptions = { seed: 1, durationSec: 120, blinkRate: 12, stimBlinks: 0.3, saccadeRate: 6, muscleRate: 3, leak: 0 };

export interface Sim {
  sfreq: number;
  n: number;
  /** Brain-only EEG (µV), channels × samples. */
  truth: Float64Array[];
  /** Recorded EEG = truth + artifacts. */
  eeg: Float64Array[];
  /** [VEOG, HEOG]. */
  eog: Float64Array[];
  /** Artifact-only part of the EEG, per type. */
  artifacts: { blink: Float64Array; vsac: Float64Array; hsac: Float64Array; muscleL: Float64Array; muscleR: Float64Array };
  /** True where any artifact exceeds 1 µV in any channel. */
  artifactMask: Uint8Array;
  /** Stimulus onsets (sample indices). */
  events: number[];
  /** Brain ERP waveform used for every trial, per channel, on the epoch time axis. */
  erpTruth: Float64Array[];
  epochTimes: number[];
}

/** Simulate one recording. */
export function simulate(o: SimOptions): Sim {
  const rand = rng(o.seed * 7919 + 13);
  const g = gaussian(rand);
  const sfreq = AC_SFREQ;
  const n = Math.round(o.durationSec * sfreq);
  const C = AC_CHANNELS.length;

  /* ---- brain background: 12 smooth sources with red-noise time courses, one alpha source ---- */
  const truth = AC_CHANNELS.map(() => new Float64Array(n));
  const nSrc = 12;
  for (let s = 0; s < nSrc; s++) {
    const dir = s === 0 ? norm([0, -0.9, 0.35]) : norm([g(), g(), Math.abs(g()) + 0.3]);
    const width = 0.5 + 0.4 * rand();
    const amp = s === 0 ? 14 : 9;
    const tc = new Float64Array(n);
    if (s === 0) {
      // alpha: AR(2) resonance near 10 Hz
      const r = 0.985;
      const w = (2 * Math.PI * 10) / sfreq;
      const a1 = 2 * r * Math.cos(w);
      const a2 = -r * r;
      for (let t = 2; t < n; t++) tc[t] = a1 * tc[t - 1] + a2 * tc[t - 2] + g();
    } else {
      for (let t = 1; t < n; t++) tc[t] = 0.9 * tc[t - 1] + g();
    }
    let ss = 0;
    for (let t = 0; t < n; t++) ss += tc[t] * tc[t];
    const k = amp / Math.sqrt(ss / n);
    AC_CHANNELS.forEach((ch, c) => {
      const p = Math.exp(-ang(POS[ch], dir) / width);
      if (p < 1e-3) return;
      const row = truth[c];
      for (let t = 0; t < n; t++) row[t] += k * p * tc[t];
    });
  }
  for (let c = 0; c < C; c++) for (let t = 0; t < n; t++) truth[c][t] += 1.0 * g();

  /* ---- ERP: frontal N2 (−5 µV at 250 ms) and parietal P3 (+8 µV at 400 ms) ---- */
  const epochTimes: number[] = [];
  for (let t = Math.round(AC_TMIN * sfreq); t <= Math.round(AC_TMAX * sfreq); t++) epochTimes.push(t / sfreq);
  const N2_DIR = norm([0, 0.9, 0.42]); // between Fpz and Fz
  const n2 = AC_CHANNELS.map((ch) => -6 * Math.exp(-ang(POS[ch], N2_DIR) / 0.6));
  const p3 = AC_CHANNELS.map((ch) => 8 * Math.exp(-ang(POS[ch], POS.Pz) / 0.6));
  const erpTruth = AC_CHANNELS.map((_, c) =>
    Float64Array.from(epochTimes, (tt) => n2[c] * Math.exp(-0.5 * ((tt - 0.25) / 0.04) ** 2) + p3[c] * Math.exp(-0.5 * ((tt - 0.4) / 0.08) ** 2)),
  );
  const events: number[] = [];
  let ev = Math.round(1.0 * sfreq);
  const i0 = Math.round(AC_TMIN * sfreq);
  while (ev + Math.round(AC_TMAX * sfreq) + 1 < n - sfreq) {
    events.push(ev);
    for (let c = 0; c < C; c++) {
      const row = truth[c];
      const e = erpTruth[c];
      for (let j = 0; j < e.length; j++) row[ev + i0 + j] += e[j];
    }
    ev += Math.round((1.2 + 0.6 * rand()) * sfreq);
  }

  /* ---- artifact source time courses (in µV at their EOG channel) ---- */
  const blink = new Float64Array(n);
  const vsac = new Float64Array(n);
  const hsac = new Float64Array(n);
  const muscleL = new Float64Array(n);
  const muscleR = new Float64Array(n);
  const addBlink = (at: number) => {
    const amp = 110 + 50 * rand();
    const tau = 0.06 * sfreq;
    for (let j = 0; j < Math.round(0.6 * sfreq) && at + j < n; j++) {
      const x = j / tau;
      blink[at + j] += amp * (x * x * Math.exp(2 - x)) / 4; // peak value amp at x = 2 (120 ms)
    }
  };
  const poisson = (ratePerMin: number, f: (at: number) => void) => {
    if (ratePerMin <= 0) return;
    let t = 0;
    for (;;) {
      t += -Math.log(1 - rand()) * (60 / ratePerMin) * sfreq;
      if (t >= n - sfreq) break;
      f(Math.round(t));
    }
  };
  poisson(o.blinkRate, addBlink);
  for (const e of events) if (rand() < o.stimBlinks) addBlink(e + Math.round((0.3 + 0.3 * rand()) * sfreq));
  const addStep = (x: Float64Array, at: number, amp: number) => {
    const dur = Math.round((0.3 + 0.6 * rand()) * sfreq);
    const ramp = Math.round(0.04 * sfreq);
    for (let j = 0; j < dur + ramp && at + j < n; j++) {
      const up = Math.min(1, j / ramp);
      const down = j > dur ? 1 - (j - dur) / ramp : 1;
      x[at + j] += amp * Math.min(up, down);
    }
  };
  poisson(o.saccadeRate, (at) => addStep(vsac, at, (rand() < 0.5 ? -1 : 1) * (30 + 20 * rand())));
  poisson(o.saccadeRate, (at) => addStep(hsac, at, (rand() < 0.5 ? -1 : 1) * (40 + 30 * rand())));
  const addMuscle = (x: Float64Array, at: number) => {
    const dur = Math.round((0.5 + 0.7 * rand()) * sfreq);
    const comps = Array.from({ length: 12 }, () => ({ f: 20 + 40 * rand(), ph: 2 * Math.PI * rand(), a: 0.5 + rand() }));
    const amp = 50 + 30 * rand();
    for (let j = 0; j < dur && at + j < n; j++) {
      const env = Math.sin((Math.PI * j) / dur) ** 2;
      let v = 0;
      for (const c of comps) v += c.a * Math.sin((2 * Math.PI * c.f * j) / sfreq + c.ph);
      x[at + j] += (amp * env * v) / 3;
    }
  };
  poisson(o.muscleRate / 2, (at) => addMuscle(muscleL, at));
  poisson(o.muscleRate / 2, (at) => addMuscle(muscleR, at));

  /* ---- mix ---- */
  const eeg = truth.map((r) => Float64Array.from(r));
  const artifactMask = new Uint8Array(n);
  for (let c = 0; c < C; c++) {
    const pb = PATTERNS.blink[c];
    const pv = PATTERNS.vsac[c];
    const ph = PATTERNS.hsac[c];
    const pl = PATTERNS.muscleL[c];
    const pr = PATTERNS.muscleR[c];
    const row = eeg[c];
    for (let t = 0; t < n; t++) {
      const a = pb * blink[t] + pv * vsac[t] + ph * hsac[t] + pl * muscleL[t] + pr * muscleR[t];
      row[t] += a;
      if (Math.abs(a) > 1) artifactMask[t] = 1;
    }
  }
  const iFp1 = AC_CHANNELS.indexOf('Fp1');
  const iFp2 = AC_CHANNELS.indexOf('Fp2');
  const iF7 = AC_CHANNELS.indexOf('F7');
  const iF8 = AC_CHANNELS.indexOf('F8');
  const veog = new Float64Array(n);
  const heog = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    veog[t] = blink[t] + vsac[t] + o.leak * 0.5 * (truth[iFp1][t] + truth[iFp2][t]) + 1.0 * g();
    heog[t] = hsac[t] + o.leak * 0.5 * (truth[iF7][t] - truth[iF8][t]) + 1.0 * g();
  }
  return { sfreq, n, truth, eeg, eog: [veog, heog], artifacts: { blink, vsac, hsac, muscleL, muscleR }, artifactMask, events, erpTruth, epochTimes };
}

/** Cut epochs [AC_TMIN, AC_TMAX] around the events, baseline-corrected on the pre-stimulus part. */
export function epochs(X: Float64Array[], events: number[], sfreq = AC_SFREQ, baseline = true): Float64Array[][] {
  const i0 = Math.round(AC_TMIN * sfreq);
  const len = Math.round((AC_TMAX - AC_TMIN) * sfreq) + 1;
  const nb = -i0;
  return events.map((e) =>
    X.map((row) => {
      const ep = row.slice(e + i0, e + i0 + len);
      if (baseline && nb > 0) {
        let m = 0;
        for (let j = 0; j < nb; j++) m += ep[j];
        m /= nb;
        for (let j = 0; j < len; j++) ep[j] -= m;
      }
      return ep;
    }),
  );
}

/** Average of epochs (trials × channels × time) over the trials where keep is true. */
export function average(eps: Float64Array[][], keep?: boolean[]): Float64Array[] {
  const C = eps[0].length;
  const len = eps[0][0].length;
  const out = Array.from({ length: C }, () => new Float64Array(len));
  let k = 0;
  eps.forEach((ep, i) => {
    if (keep && !keep[i]) return;
    k++;
    for (let c = 0; c < C; c++) for (let j = 0; j < len; j++) out[c][j] += ep[c][j];
  });
  if (k) for (const r of out) for (let j = 0; j < len; j++) r[j] /= k;
  return out;
}

export function rms(x: ArrayLike<number>, mask?: ArrayLike<number>, want = 1): number {
  let s = 0;
  let k = 0;
  for (let i = 0; i < x.length; i++) {
    if (mask && mask[i] !== want) continue;
    s += x[i] * x[i];
    k++;
  }
  return k ? Math.sqrt(s / k) : NaN;
}
