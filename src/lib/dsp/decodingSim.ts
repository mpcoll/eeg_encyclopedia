/**
 * Simulated two-class epochs for the temporal-generalization page: the archetypes of King & Dehaene
 * (2014). Each scenario is a set of spatial patterns (random unit vectors over the channels) with
 * time courses; class 1 adds +½·amplitude·pattern, class 0 adds −½·amplitude·pattern, on top of
 * Gaussian noise that is partly shared across channels (as volume conduction makes it).
 */
import type { EpochArray } from './decoding';
import { rng } from './random';

export type TgScenario = 'sustained' | 'chain' | 'reversal' | 'reactivation' | 'ramp';

export const TG_SCENARIOS: { value: TgScenario; label: string; expect: string }[] = [
  { value: 'sustained', label: 'Sustained', expect: 'one pattern held from 150 to 550 ms: a square' },
  { value: 'chain', label: 'Chain', expect: 'six patterns in turn, about 66 ms each: a thin diagonal' },
  { value: 'reversal', label: 'Reversal', expect: 'one pattern, then its sign flipped: below-chance off-diagonal blocks' },
  { value: 'reactivation', label: 'Reactivation', expect: 'pattern A, then B, then A again: off-diagonal islands' },
  { value: 'ramp', label: 'Slow ramp', expect: 'one pattern growing steadily: an asymmetric square' },
];

export interface TgSimOptions {
  scenario: TgScenario;
  nTrials?: number; // per class
  nChan?: number;
  /** Samples at 50 Hz from −100 ms. */
  nTimes?: number;
  /** Signal amplitude relative to the noise SD per channel. */
  snr?: number;
  /** SD of each trial's latency shift (ms). */
  jitterMs?: number;
  seed?: number;
}

export const TG_SFREQ = 50;
export const TG_TMIN_MS = -100;

function gauss(rand: () => number): () => number {
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const s = spare;
      spare = null;
      return s;
    }
    let u = 0;
    while (u === 0) u = rand();
    const v = rand();
    const r = Math.sqrt(-2 * Math.log(u));
    spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  };
}

/** Smooth window: 0 before a, 1 between a and b, with 30 ms raised-cosine edges (times in ms). */
function win(t: number, a: number, b: number, edge = 30): number {
  if (t <= a - edge || t >= b + edge) return 0;
  if (t < a) return 0.5 - 0.5 * Math.cos((Math.PI * (t - a + edge)) / edge);
  if (t > b) return 0.5 + 0.5 * Math.cos((Math.PI * (t - b)) / edge);
  return 1;
}

/** Time courses (one per pattern) of a scenario at time t (ms). */
export function scenarioCourses(s: TgScenario, t: number): number[] {
  switch (s) {
    case 'sustained':
      return [win(t, 150, 550)];
    case 'chain':
      // six codes centred 185…515 ms, each fully on for 50 ms, handing over to the next
      return Array.from({ length: 6 }, (_, k) => win(t, 160 + 66 * k, 210 + 66 * k, 16));
    case 'reversal':
      return [win(t, 120, 260) - win(t, 340, 480)];
    case 'reactivation':
      return [win(t, 120, 200) + win(t, 420, 500), win(t, 260, 340)];
    case 'ramp':
      return [t <= 100 ? 0 : t >= 600 ? (t < 640 ? 1 : 0) : (t - 100) / 500];
  }
}

export function simulateTg(opts: TgSimOptions): { ep: EpochArray; y: Uint8Array; timesMs: number[]; patterns: Float64Array[] } {
  const nPer = opts.nTrials ?? 60;
  const nChan = opts.nChan ?? 16;
  const nTimes = opts.nTimes ?? 40;
  const snr = opts.snr ?? 0.5;
  const jitter = opts.jitterMs ?? 0;
  const rand = rng(opts.seed ?? 1);
  const g = gauss(rand);
  const timesMs = Array.from({ length: nTimes }, (_, i) => TG_TMIN_MS + (1000 * i) / TG_SFREQ);
  const nPat = scenarioCourses(opts.scenario, 0).length;
  // Patterns: random unit vectors with zero mean over channels (as after an average reference, which
  // also makes them orthogonal to the shared noise), made orthogonal to each other (Gram–Schmidt), so
  // that different codes share nothing and the archetypes come out clean
  const patterns: Float64Array[] = [];
  for (let k = 0; k < nPat; k++) {
    const v = Float64Array.from({ length: nChan }, () => g());
    const mean = v.reduce((x, z) => x + z, 0) / nChan; // average reference: patterns sum to zero
    for (let c = 0; c < nChan; c++) v[c] -= mean;
    for (const q of patterns) {
      let d = 0;
      for (let c = 0; c < nChan; c++) d += v[c] * q[c];
      for (let c = 0; c < nChan; c++) v[c] -= d * q[c];
    }
    const n = Math.hypot(...v);
    patterns.push(v.map((x) => x / n));
  }
  const nTrials = 2 * nPer;
  const data = new Float64Array(nTrials * nChan * nTimes);
  const y = new Uint8Array(nTrials);
  const shared = 0.6; // share of the noise variance common to all channels
  for (let i = 0; i < nTrials; i++) {
    const cls = i < nPer ? 0 : 1;
    y[i] = cls;
    const sign = cls ? 0.5 : -0.5;
    const shift = jitter > 0 ? g() * jitter : 0;
    for (let ti = 0; ti < nTimes; ti++) {
      const c = scenarioCourses(opts.scenario, timesMs[ti] - shift);
      const common = g() * Math.sqrt(shared);
      for (let ch = 0; ch < nChan; ch++) {
        let v = common + g() * Math.sqrt(1 - shared);
        for (let k = 0; k < nPat; k++) v += sign * snr * c[k] * patterns[k][ch] * Math.sqrt(nChan);
        data[(i * nChan + ch) * nTimes + ti] = v;
      }
    }
  }
  return { ep: { data, nTrials, nChan, nTimes }, y, timesMs, patterns };
}
