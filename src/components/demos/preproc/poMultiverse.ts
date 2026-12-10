/**
 * A small processing multiverse on ERP CORE participant averages (preprocessing/pipeline-order).
 * Every step left to vary is linear except the final measurement, so each pipeline is computed on
 * the participant's difference wave: reference -> channel(s) -> low-pass -> baseline -> measure.
 */
import { contraIpsi, meanInWindow, type ErpcoreAverages, type ErpcoreParadigm } from '../../../lib/data/erpcore';
import { mneFilter } from '../../../lib/dsp/pipelineFilter';
import { pTwoSided, tCrit } from '../../../lib/dsp/stats';

export type RefOpt = 'orig' | 'avg';
export type MeasureOpt = 'mean' | 'peak';

export interface Spec {
  lp: number | null;
  ref: RefOpt;
  base: [number, number];
  /** Channel name, 'ROI' (mean of the three channels), or the left channel of a contra/ipsi pair. */
  elec: string;
  win: [number, number];
  measure: MeasureOpt;
}

export interface ForkOption<T> {
  value: T;
  label: string;
}

export interface Forks {
  lp: ForkOption<number | null>[];
  ref: ForkOption<RefOpt>[];
  base: ForkOption<[number, number]>[];
  elec: ForkOption<string>[];
  win: ForkOption<[number, number]>[];
  measure: ForkOption<MeasureOpt>[];
}

/** Neighbouring channels (or contra/ipsi pairs, by left channel) tried as alternatives to the authors'. */
const ELECTRODES: Record<ErpcoreParadigm, string[]> = {
  n170: ['PO8', 'P8', 'O2'],
  mmn: ['FCz', 'Fz', 'Cz'],
  n2pc: ['PO7', 'P7', 'PO3'],
  n400: ['CPz', 'Cz', 'Pz'],
  p3: ['Pz', 'CPz', 'Cz'],
  lrp: ['C3', 'FC3', 'C5'],
  ern: ['FCz', 'Fz', 'Cz'],
};

/** Milliseconds with a typographic minus. */
const minus = (v: number) => (v < 0 ? '−' : '') + Math.abs(v);

export const isLateralized = (p: ErpcoreParadigm) => p === 'n2pc' || p === 'lrp';

function pairLabel(avg: ErpcoreAverages, left: string): string {
  const pair = avg.meta.contra_ipsi_pairs?.find((q) => q[0] === left);
  return pair ? `${pair[0]}/${pair[1]}` : left;
}

/** The options of each fork for one paradigm; the first option of each is the authors' choice. */
export function paradigmForks(p: ErpcoreParadigm, avg: ErpcoreAverages): Forks {
  const m = avg.meta.measurement;
  const [b0, b1] = m.baseline_ms;
  const base: ForkOption<[number, number]>[] = [
    { value: [b0, b1], label: `${minus(b0)} to ${minus(b1)} ms (authors)` },
    { value: [b1 - 100, b1], label: `${minus(b1 - 100)} to ${minus(b1)} ms` },
  ];
  if (avg.meta.lock === 'response') base.push({ value: [-200, 0], label: '−200 to 0 ms' });
  const [w0, w1] = m.window_ms;
  const els = ELECTRODES[p];
  const lat = isLateralized(p);
  return {
    lp: [
      { value: null, label: 'none (authors)' },
      { value: 30, label: '30 Hz' },
      { value: 20, label: '20 Hz' },
      { value: 15, label: '15 Hz' },
    ],
    ref: [
      { value: 'orig', label: 'P9/P10 average (authors)' },
      { value: 'avg', label: 'average of 28 channels' },
    ],
    base,
    elec: [
      ...els.map((e, i) => ({ value: e, label: (lat ? pairLabel(avg, e) : e) + (i === 0 ? ' (authors)' : '') })),
      { value: 'ROI', label: `mean of ${els.map((e) => (lat ? pairLabel(avg, e) : e)).join(', ')}` },
    ],
    win: [
      { value: [w0, w1], label: `${minus(w0)} to ${minus(w1)} ms (authors)` },
      { value: [w0 - 50, w1 - 50], label: `${minus(w0 - 50)} to ${minus(w1 - 50)} ms` },
      { value: [w0 + 50, w1 + 50], label: `${minus(w0 + 50)} to ${minus(w1 + 50)} ms` },
    ],
    measure: [
      { value: 'mean', label: 'mean amplitude (authors)' },
      { value: 'peak', label: 'peak amplitude' },
    ],
  };
}

export function allSpecs(f: Forks): Spec[] {
  const out: Spec[] = [];
  for (const lp of f.lp)
    for (const ref of f.ref)
      for (const base of f.base)
        for (const elec of f.elec)
          for (const win of f.win)
            for (const measure of f.measure)
              out.push({ lp: lp.value, ref: ref.value, base: base.value, elec: elec.value, win: win.value, measure: measure.value });
  return out;
}

/** Difference wave of one participant for a reference and channel choice (before filtering). */
function differenceWave(avg: ErpcoreAverages, p: ErpcoreParadigm, s: number, ref: RefOpt, elec: string): Float64Array {
  const n = avg.meta.n_times;
  const chans = avg.meta.channels;
  const els = elec === 'ROI' ? ELECTRODES[p] : [elec];
  const out = new Float64Array(n);
  if (isLateralized(p)) {
    // contra - ipsi: the reference cancels, so `ref` makes no difference here.
    for (const e of els) {
      const { contra, ipsi } = contraIpsi(avg, s, e);
      for (let i = 0; i < n; i++) out[i] += (contra[i] - ipsi[i]) / els.length;
    }
    return out;
  }
  const [A, B] = [avg.data[0][s], avg.data[1][s]];
  let meanA: Float64Array | null = null;
  let meanB: Float64Array | null = null;
  if (ref === 'avg') {
    meanA = new Float64Array(n);
    meanB = new Float64Array(n);
    for (let c = 0; c < chans.length; c++)
      for (let i = 0; i < n; i++) {
        meanA[i] += A[c][i] / chans.length;
        meanB[i] += B[c][i] / chans.length;
      }
  }
  for (const e of els) {
    const c = chans.indexOf(e);
    if (c < 0) throw new Error(`unknown channel ${e}`);
    for (let i = 0; i < n; i++) {
      let d = A[c][i] - B[c][i];
      if (meanA && meanB) d -= meanA[i] - meanB[i];
      out[i] += d / els.length;
    }
  }
  return out;
}

function nearestIndex(times: Float64Array, ms: number): number {
  let best = 0;
  for (let i = 1; i < times.length; i++) if (Math.abs(times[i] * 1000 - ms) < Math.abs(times[best] * 1000 - ms)) best = i;
  return best;
}

function peakInWindow(x: ArrayLike<number>, times: Float64Array, win: [number, number], sign: number): number {
  const i0 = nearestIndex(times, win[0]);
  const i1 = nearestIndex(times, win[1]);
  let best = -Infinity;
  for (let i = i0; i <= i1; i++) best = Math.max(best, sign * x[i]);
  return sign * best;
}

export interface Multiverse {
  specs: Spec[];
  /** scores[pipeline][participant]: difference score (µV). */
  scores: Float64Array[];
  stats: { mean: number; sd: number; t: number; p: number; dz: number }[];
  n: number;
}

function groupStats(x: Float64Array) {
  const n = x.length;
  let s = 0;
  for (const v of x) s += v;
  const mean = s / n;
  let ss = 0;
  for (const v of x) ss += (v - mean) ** 2;
  const sd = Math.sqrt(ss / (n - 1));
  const t = (mean / sd) * Math.sqrt(n);
  return { mean, sd, t, p: pTwoSided(t, n - 1), dz: mean / sd };
}

/** Difference wave of one participant after the linear steps of a pipeline (for plotting). */
export function processedWave(avg: ErpcoreAverages, p: ErpcoreParadigm, s: number, spec: Spec): Float64Array {
  let d = differenceWave(avg, p, s, spec.ref, spec.elec);
  if (spec.lp !== null) d = mneFilter(d, avg.meta.sfreq, null, spec.lp, 'edge'); // as Evoked.filter pads
  const b = meanInWindow(d, avg.times, spec.base);
  return d.map((v) => v - b);
}

export function computeMultiverse(avg: ErpcoreAverages, p: ErpcoreParadigm, forks: Forks): Multiverse {
  const specs = allSpecs(forks);
  const nS = avg.meta.subjects.length;
  const sign = avg.meta.measurement.area_latency_polarity === 'positive' ? 1 : -1;
  // Cache the filtered difference waves per (participant, ref, elec, lp).
  const cache = new Map<string, Float64Array>();
  const wave = (s: number, ref: RefOpt, elec: string, lp: number | null) => {
    const key = `${s}|${ref}|${elec}|${lp}`;
    let w = cache.get(key);
    if (!w) {
      w = differenceWave(avg, p, s, ref, elec);
      if (lp !== null) w = mneFilter(w, avg.meta.sfreq, null, lp, 'edge');
      cache.set(key, w);
    }
    return w;
  };
  const scores = specs.map((sp) => {
    const out = new Float64Array(nS);
    for (let s = 0; s < nS; s++) {
      const w = wave(s, sp.ref, sp.elec, sp.lp);
      const b = meanInWindow(w, avg.times, sp.base);
      out[s] = sp.measure === 'mean' ? meanInWindow(w, avg.times, sp.win) - b : peakInWindow(w, avg.times, sp.win, sign) - b;
    }
    return out;
  });
  return { specs, scores, stats: scores.map(groupStats), n: nS };
}

/**
 * Null distribution by random sign flips of each participant's scores (no condition effect):
 * the share of flips in which at least one pipeline reaches p < .05, and the mean share of
 * significant pipelines per flip.
 */
export function signFlipNull(mv: Multiverse, nPerm: number, rand: () => number): { anySig: number; meanShareSig: number } {
  const n = mv.n;
  const crit = tCrit(n - 1);
  const sumsq = mv.scores.map((x) => x.reduce((s, v) => s + v * v, 0));
  let any = 0;
  let share = 0;
  const signs = new Float64Array(n);
  for (let r = 0; r < nPerm; r++) {
    for (let i = 0; i < n; i++) signs[i] = rand() < 0.5 ? -1 : 1;
    let nSig = 0;
    for (let k = 0; k < mv.scores.length; k++) {
      const x = mv.scores[k];
      let s = 0;
      for (let i = 0; i < n; i++) s += signs[i] * x[i];
      const mean = s / n;
      const sd = Math.sqrt(Math.max(0, (sumsq[k] - n * mean * mean) / (n - 1)));
      if (Math.abs((mean / sd) * Math.sqrt(n)) > crit) nSig++;
    }
    if (nSig > 0) any++;
    share += nSig / mv.scores.length;
  }
  return { anySig: any / nPerm, meanShareSig: share / nPerm };
}

export function sameSpec(a: Spec, b: Spec): boolean {
  return a.lp === b.lp && a.ref === b.ref && a.base[0] === b.base[0] && a.base[1] === b.base[1] && a.elec === b.elec && a.win[0] === b.win[0] && a.measure === b.measure;
}
