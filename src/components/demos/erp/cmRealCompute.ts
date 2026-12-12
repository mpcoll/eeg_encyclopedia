/**
 * CMRealData's computation (ERP CORE P3 single trials, 34 participants: bootstrap, split-half and
 * shuffles, seconds on a phone), run in a Web Worker (cmReal.worker.ts) that also loads the data.
 */
import { loadErpcoreTrials, type ErpcoreTrials } from '../../../lib/data/erpcore';
import { analyzeReal, reliabilityCurve, type RealSubject } from './cmpReal';

/** Rare trials per participant; the last step (Infinity) uses every accepted trial. 26 is the smallest count any participant has. */
export const NS = [6, 8, 12, 16, 20, 26, Infinity];
export const CURVE_NS = [6, 8, 12, 16, 20, 26];
export const N_BOOT = 100;
export const N_SPLITS = 50;
export const N_SHUFFLES = 20;
export const N_BOOT_CURVE = 50;
export interface Loaded {
  times: Float64Array;
  timesMs: number[];
  sfreq: number;
  subjects: RealSubject[];
  ids: number[];
}

export function prepare(d: ErpcoreTrials): Loaded {
  return {
    times: d.times,
    timesMs: Array.from(d.times, (t) => 1000 * t),
    sfreq: d.meta.sfreq,
    subjects: d.subjects.map((s) => ({
      rare: s.trials.rare.filter((_, i) => !s.flagged.rare[i]),
      frequent: s.trials.frequent.filter((_, i) => !s.flagged.frequent[i]),
    })),
    ids: d.subjects.map((s) => s.subject),
  };
}


let loaded: Promise<{ data: Loaded; curve: ReturnType<typeof reliabilityCurve> }> | null = null;

/** In the worker: the analysis for the given options, with the data and the (fixed) reliability curve. */
export async function cmReal(opts: { nRare: number; lowpass: boolean; seed: number }) {
  // Fixed curve: unfiltered averages, first random subsample.
  loaded ??= loadErpcoreTrials('p3').then((d) => {
    const data = prepare(d);
    return { data, curve: reliabilityCurve(data.subjects, data.times, data.sfreq, CURVE_NS, false, 1, N_BOOT_CURVE) };
  });
  const { data, curve } = await loaded;
  const result = analyzeReal(data.subjects, data.times, data.sfreq, { ...opts, nBoot: N_BOOT, nSplits: N_SPLITS, nShuffles: N_SHUFFLES });
  return { result, curve, timesMs: data.timesMs, ids: data.ids };
}

export type CmRealOut = Awaited<ReturnType<typeof cmReal>>;
