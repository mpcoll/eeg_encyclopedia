/**
 * Scenarios for comparing PAC estimators on simulated data (compare-pac page).
 * Each repetition draws a new signal, extracts 6 Hz phase and 80 Hz amplitude (± 7 Hz, the
 * sidebands of the modulation included) and computes every estimator with a surrogate test.
 */
import {
  ampBand,
  pacSignals,
  pacStat,
  phaseBand,
  preparePac,
  simulatePac,
  surrogateShifts,
  PAC_ESTIMATORS,
  type PacEstimator,
  type PacSimOptions,
  type PacStat,
} from './pac';

export const ARENA_SFREQ = 512;
export const ARENA_FP = 6;
export const ARENA_FA = 80;
/** Amplitude band 80 ± 7 Hz: wide enough for the ± 6 Hz sidebands (± (f_phase + 1) Hz). */
export const ARENA_WIDTH = 14;

export type ScenarioId = 'null' | 'weak' | 'strong' | 'biphasic' | 'short' | 'sharp' | 'gammaPower' | 'slowPower';

export interface Condition {
  label: string;
  sim: Partial<PacSimOptions>;
}

export interface Scenario {
  id: ScenarioId;
  label: string;
  /** One condition, or two to compare (same coupling, something else changed). */
  conditions: Condition[];
  /** True coupling present? (for reading detection rates as power or false positives) */
  coupled: boolean;
}

export const BASE_SIM: PacSimOptions = {
  sfreq: ARENA_SFREQ,
  n: 16384,
  fSlow: ARENA_FP,
  slowAmp: 1,
  fFast: ARENA_FA,
  fastHalfWidth: 10,
  fastAmp: 0.15,
  coupling: 0,
  noise: 1,
  seed: 1,
};

export const SCENARIOS: Scenario[] = [
  { id: 'null', label: 'No coupling', coupled: false, conditions: [{ label: 'no coupling', sim: { coupling: 0 } }] },
  { id: 'weak', label: 'Weak coupling', coupled: true, conditions: [{ label: 'c = 0.2', sim: { coupling: 0.2 } }] },
  { id: 'strong', label: 'Strong coupling', coupled: true, conditions: [{ label: 'c = 0.5', sim: { coupling: 0.5 } }] },
  {
    id: 'biphasic',
    label: 'Biphasic coupling',
    coupled: true,
    conditions: [{ label: 'c = 0.5, two preferred phases', sim: { coupling: 0.5, couplingShape: 'bi' } }],
  },
  { id: 'short', label: 'Short recording (4 s)', coupled: true, conditions: [{ label: 'c = 0.5, 4 s', sim: { coupling: 0.5, n: 2048 } }] },
  {
    id: 'sharp',
    label: 'Sawtooth rhythm, no coupling',
    coupled: false,
    conditions: [{ label: 'sawtooth, c = 0', sim: { coupling: 0, sharpness: 1 } }],
  },
  {
    id: 'gammaPower',
    label: 'Same coupling, more fast power',
    coupled: true,
    conditions: [
      { label: 'A: fast amplitude 0.15', sim: { coupling: 0.3 } },
      { label: 'B: fast amplitude 0.3', sim: { coupling: 0.3, fastAmp: 0.3 } },
    ],
  },
  {
    id: 'slowPower',
    label: 'Same coupling, weaker slow rhythm',
    coupled: true,
    conditions: [
      { label: 'A: slow amplitude 1', sim: { coupling: 0.3 } },
      { label: 'B: slow amplitude 0.3', sim: { coupling: 0.3, slowAmp: 0.3 } },
    ],
  },
];

export type RepResult = Record<PacEstimator, PacStat>;

/** One repetition of one condition: a new signal (seed), all estimators with surrogates. */
export function runRep(cond: Condition, rep: number, nSurr: number): RepResult {
  const o: PacSimOptions = { ...BASE_SIM, ...cond.sim, seed: 1000 + rep };
  const sim = simulatePac(o);
  // 1 s edges for 32 s recordings; 0.5 s for the 4 s one
  const edge = o.n >= 8192 ? ARENA_SFREQ : ARENA_SFREQ / 2;
  const s = pacSignals(sim.x, ARENA_SFREQ, phaseBand(ARENA_FP), ampBand(ARENA_FA, ARENA_WIDTH), edge);
  const p = preparePac(s);
  const shifts = surrogateShifts(p.n, nSurr, Math.min(ARENA_SFREQ, Math.floor(p.n / 4)), 500 + rep);
  const out = {} as RepResult;
  for (const e of PAC_ESTIMATORS) out[e] = pacStat(p, e, shifts);
  return out;
}

export interface Summary {
  mean: number;
  sd: number;
  zMean: number;
  detected: number;
}

export function summarize(reps: RepResult[], est: PacEstimator, alpha = 0.05): Summary {
  const v = reps.map((r) => r[est].value);
  const z = reps.map((r) => r[est].z);
  const n = v.length;
  const mean = v.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, n - 1));
  return { mean, sd, zMean: z.reduce((a, b) => a + b, 0) / n, detected: reps.filter((r) => r[est].p < alpha).length / n };
}
