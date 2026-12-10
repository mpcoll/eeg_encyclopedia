/**
 * Simulated 10 s recording for the artifact mixer on the preprocessing/artifact-gallery page: a
 * background of 1/f noise and posterior alpha, plus artifacts that can be switched on one by one.
 * Amplitudes and channel weights are illustrative (typical orders of magnitude), not measured.
 */
import { shapedNoise } from '../../../lib/dsp/sampling';
import { gaussian, rng } from '../../../lib/dsp/random';

export const AG_SFREQ = 256;
export const AG_DUR = 10;
export const AG_N = AG_SFREQ * AG_DUR;
export const AG_CHANNELS = ['Fp1', 'Fp2', 'F7', 'F8', 'Cz', 'T7', 'T8', 'O1'] as const;
export type AgChannel = (typeof AG_CHANNELS)[number];

export type ArtifactId = 'blink' | 'saccade' | 'muscle' | 'ecg' | 'line' | 'drift' | 'pop';
export const ARTIFACTS: { id: ArtifactId; label: string }[] = [
  { id: 'blink', label: 'Blinks' },
  { id: 'saccade', label: 'Horizontal saccades' },
  { id: 'muscle', label: 'Muscle (jaw clench)' },
  { id: 'ecg', label: 'Heartbeat (ECG)' },
  { id: 'line', label: 'Line noise' },
  { id: 'drift', label: 'Sweat / skin potential' },
  { id: 'pop', label: 'Electrode pop' },
];

/** Channel weights (fraction of the artifact's peak amplitude at each channel). */
const W: Record<ArtifactId, number[]> = {
  //          Fp1    Fp2    F7     F8     Cz     T7     T8     O1
  blink: [1, 1, 0.45, 0.45, 0.15, 0.08, 0.08, -0.05],
  saccade: [-0.35, 0.35, -1, 1, 0, -0.3, 0.3, 0],
  muscle: [0.15, 0.15, 0.6, 0.6, 0.05, 1, 1, 0.1],
  ecg: [0.2, -0.1, 0.4, -0.2, 0.1, 1, -0.5, 0.3],
  line: [0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 1, 0.15],
  drift: [0.2, 0.1, 1, 0.2, 0, 0.6, 0.1, 0],
  pop: [0, 0, 0, 0, 0, 0, 0, 1],
};

export const BLINK_TIMES = [1.6, 6.3];
export const SACCADE_TIMES = [3.4, 4.6]; // rightward, then back
export const MUSCLE_SPAN: [number, number] = [7.2, 8.4];
export const POP_TIME = 9.0;
export const HEART_PERIOD = 0.88; // s (68 beats per minute)

export interface AgSim {
  times: Float64Array;
  background: Float64Array[];
  artifacts: Record<ArtifactId, Float64Array[]>;
}

const raisedCos = (t: number, t0: number, width: number) => (Math.abs(t - t0) < width / 2 ? 0.5 + 0.5 * Math.cos((2 * Math.PI * (t - t0)) / width) : 0);

export function simulateArtifacts(lineHz: 50 | 60): AgSim {
  const randn = gaussian(rng(11));
  const times = Float64Array.from({ length: AG_N }, (_, i) => i / AG_SFREQ);
  const alphaW = [0.1, 0.1, 0.15, 0.15, 0.5, 0.3, 0.3, 1];
  const alpha = shapedNoise(AG_N, AG_SFREQ, (f) => Math.exp(-0.5 * ((f - 10) / 0.8) ** 2), 1, randn);
  const background = AG_CHANNELS.map((_, c) => {
    const pink = shapedNoise(AG_N, AG_SFREQ, (f) => (f > 0.3 ? 1 / f ** 0.9 : 0), 7, randn);
    return Float64Array.from(pink, (v, i) => v + 9 * alphaW[c] * alpha[i]);
  });

  // Time courses (µV at weight 1).
  const blink = Float64Array.from(times, (t) => 110 * BLINK_TIMES.reduce((s, t0) => s + raisedCos(t, t0, 0.32), 0));
  const saccade = Float64Array.from(times, (t) => {
    // Corneo-retinal step (gaze right between the two saccades) with a short spike potential at each onset.
    const ramp = (t0: number) => Math.min(1, Math.max(0, (t - t0) / 0.04));
    const pos = 45 * (ramp(SACCADE_TIMES[0]) - ramp(SACCADE_TIMES[1]));
    const spike = (t0: number, sign: number) => {
      const u = (t - t0) / 0.006;
      return sign * 18 * u * Math.exp(-0.5 * u * u);
    };
    return pos + spike(SACCADE_TIMES[0], 1) + spike(SACCADE_TIMES[1], -1);
  });
  const emgRaw = shapedNoise(AG_N, AG_SFREQ, (f) => (f < 20 ? (f / 20) ** 3 : 1), 1, randn);
  const muscle = Float64Array.from(emgRaw, (v, i) => {
    const t = times[i];
    const env = t < MUSCLE_SPAN[0] || t > MUSCLE_SPAN[1] ? 0 : Math.sin((Math.PI * (t - MUSCLE_SPAN[0])) / (MUSCLE_SPAN[1] - MUSCLE_SPAN[0])) ** 0.5;
    return 40 * env * v;
  });
  const ecg = Float64Array.from(times, (t) => {
    const ph = ((t + 0.3) % HEART_PERIOD) / HEART_PERIOD; // fraction of the cardiac cycle
    const qrs = Math.exp(-0.5 * ((ph - 0.3) / 0.012) ** 2) - 0.25 * Math.exp(-0.5 * ((ph - 0.33) / 0.015) ** 2);
    const tw = 0.25 * Math.exp(-0.5 * ((ph - 0.6) / 0.05) ** 2);
    return 9 * (qrs + tw);
  });
  const line = Float64Array.from(times, (t) => 18 * Math.sin(2 * Math.PI * lineHz * t + 0.7));
  const drift = Float64Array.from(times, (t) => 70 * (Math.sin(2 * Math.PI * 0.12 * t + 0.5) + 0.6 * Math.sin(2 * Math.PI * 0.31 * t + 2)) / 1.6);
  const pop = Float64Array.from(times, (t) => (t >= POP_TIME ? 160 * Math.exp(-(t - POP_TIME) / 0.25) : 0));

  const course: Record<ArtifactId, Float64Array> = { blink, saccade, muscle, ecg, line, drift, pop };
  const artifacts = Object.fromEntries(
    (Object.keys(course) as ArtifactId[]).map((id) => [id, AG_CHANNELS.map((_, c) => Float64Array.from(course[id], (v) => v * W[id][c]))]),
  ) as Record<ArtifactId, Float64Array[]>;
  return { times, background, artifacts };
}

export function mix(sim: AgSim, on: Set<ArtifactId>): Float64Array[] {
  return sim.background.map((b, c) => {
    const y = Float64Array.from(b);
    for (const id of on) {
      const a = sim.artifacts[id][c];
      for (let i = 0; i < y.length; i++) y[i] += a[i];
    }
    return y;
  });
}

export const AG_WEIGHTS = W;
