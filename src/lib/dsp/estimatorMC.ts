/**
 * Monte-Carlo evaluation of spectral estimators on signals with a known PSD (compare-spectral page):
 * run one estimator on many realizations, then measure its bias (dB re the true PSD) and its
 * relative standard deviation (SD / mean across realizations) at each frequency.
 */
import { enbw, multitaperTapers, multitaperWithTapers, type TaperSet } from './arProcess';
import { getWindow, welch, type WindowName } from './spectrum';

export type EstimatorSpec =
  | { kind: 'periodogram'; window: WindowName }
  | { kind: 'welch'; segSec: number; overlap: number; window: WindowName; average: 'mean' | 'median' }
  | { kind: 'multitaper'; bandwidth: number; adaptive: boolean };

export interface MCRun {
  freqs: Float64Array;
  /** One PSD per realization, on `freqs`. */
  psds: Float64Array[];
  /** Number of averaged segments or tapers. */
  k: number;
  /** Equivalent noise bandwidth of the estimator's spectral window (Hz). */
  enbwHz: number;
  /** Computing time of one estimate from scratch (ms), averaged over realizations. */
  msPer: number;
}

const taperCache = new Map<string, { set: TaperSet; ms: number }>();

/**
 * Tapers for n samples, cached, with the time it took to compute them (for long signals this is the
 * expensive part, and MNE recomputes them at every call).
 */
export function cachedTapers(n: number, sfreq: number, bandwidth: number): { set: TaperSet; ms: number } {
  const key = `${n}/${sfreq}/${bandwidth}`;
  let t = taperCache.get(key);
  if (!t) {
    const t0 = performance.now();
    const set = multitaperTapers(n, sfreq, bandwidth);
    t = { set, ms: performance.now() - t0 };
    taperCache.set(key, t);
  }
  return t;
}

function taperENBW(set: TaperSet, sfreq: number): number {
  let area = 0;
  let peak = 0;
  set.tapers.forEach((t, k) => {
    let s1 = 0;
    let s2 = 0;
    for (const v of t) (s1 += v), (s2 += v * v);
    area += set.lam[k] * s2;
    peak += set.lam[k] * s1 * s1;
  });
  return (sfreq * area) / peak;
}

/** Run an estimator on every realization (all of the same length). */
export function runEstimator(xs: Float64Array[], sfreq: number, spec: EstimatorSpec): MCRun {
  const n = xs[0].length;
  if (spec.kind === 'multitaper') {
    const { set, ms } = cachedTapers(n, sfreq, spec.bandwidth);
    const t0 = performance.now();
    const res = xs.map((x) => multitaperWithTapers(x, sfreq, set, spec.adaptive));
    const t1 = performance.now();
    // Cost of one estimate from scratch: computing the tapers plus applying them.
    return { freqs: res[0].freqs, psds: res.map((r) => r.psd), k: set.lam.length, enbwHz: taperENBW(set, sfreq), msPer: ms + (t1 - t0) / xs.length };
  }
  const nPerSeg = spec.kind === 'periodogram' ? n : Math.min(n, Math.round(spec.segSec * sfreq));
  const nOverlap = spec.kind === 'welch' ? Math.round(spec.overlap * nPerSeg) : 0;
  const average = spec.kind === 'welch' ? spec.average : 'mean';
  const t0 = performance.now();
  const res = xs.map((x) => welch(x, sfreq, { nFft: nPerSeg, nPerSeg, nOverlap, window: spec.window, average }));
  const t1 = performance.now();
  return { freqs: res[0].freqs, psds: res.map((r) => r.psd), k: res[0].nSegments, enbwHz: enbw(getWindow(spec.window, nPerSeg), sfreq), msPer: (t1 - t0) / xs.length };
}

export interface MCSummary {
  freqs: Float64Array;
  mean: Float64Array;
  /** SD / mean across realizations, per frequency. */
  relSD: Float64Array;
  truth: Float64Array;
}

export function summarize(run: MCRun, truth: (f: number) => number): MCSummary {
  const nF = run.freqs.length;
  const R = run.psds.length;
  const mean = new Float64Array(nF);
  const relSD = new Float64Array(nF);
  for (let b = 0; b < nF; b++) {
    let s = 0;
    let s2 = 0;
    for (const p of run.psds) (s += p[b]), (s2 += p[b] * p[b]);
    const m = s / R;
    mean[b] = m;
    relSD[b] = Math.sqrt(Math.max(0, (s2 - R * m * m) / (R - 1))) / m;
  }
  return { freqs: run.freqs, mean, relSD, truth: run.freqs.map(truth) };
}

/** Median of the relative SD over bins in [f1, f2]. */
export function medianRelSD(s: MCSummary, f1: number, f2: number): number {
  const v: number[] = [];
  s.freqs.forEach((f, b) => f >= f1 && f <= f2 && v.push(s.relSD[b]));
  v.sort((a, b) => a - b);
  const m = v.length;
  return m ? (m % 2 ? v[(m - 1) / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2])) : NaN;
}

/**
 * Bias in dB: 10·log10 of the mean estimate over the true PSD, both averaged over bins in [f1, f2],
 * with its Monte-Carlo standard error (delta method).
 */
export function biasDb(s: MCSummary, run: MCRun, f1: number, f2: number): { db: number; se: number } {
  const bins: number[] = [];
  s.freqs.forEach((f, b) => f >= f1 - 1e-9 && f <= f2 + 1e-9 && bins.push(b));
  if (!bins.length) return { db: NaN, se: NaN };
  const R = run.psds.length;
  const per = run.psds.map((p) => bins.reduce((a, b) => a + p[b], 0) / bins.length);
  const m = per.reduce((a, v) => a + v, 0) / R;
  const sd = Math.sqrt(per.reduce((a, v) => a + (v - m) ** 2, 0) / (R - 1));
  const t = bins.reduce((a, b) => a + s.truth[b], 0) / bins.length;
  return { db: 10 * Math.log10(m / t), se: (10 / Math.LN10) * (sd / m / Math.sqrt(R)) };
}

/** Value of a PSD at the bin nearest to f. */
export function atFreq(freqs: ArrayLike<number>, psd: ArrayLike<number>, f: number): number {
  const df = freqs[1] - freqs[0];
  return psd[Math.max(0, Math.min(psd.length - 1, Math.round((f - freqs[0]) / df)))];
}

/** Linear interpolation of dB values from `freqs` onto `grid` (NaN outside). */
export function interpDb(freqs: ArrayLike<number>, psd: ArrayLike<number>, grid: ArrayLike<number>): number[] {
  const out: number[] = [];
  const df = freqs[1] - freqs[0];
  for (let i = 0; i < grid.length; i++) {
    const pos = (grid[i] - freqs[0]) / df;
    const j = Math.floor(pos);
    if (j < 0 || j >= psd.length - 1) {
      out.push(j === psd.length - 1 && pos - j < 1e-9 ? 10 * Math.log10(psd[j]) : NaN);
      continue;
    }
    const a = 10 * Math.log10(psd[j]);
    const b = 10 * Math.log10(psd[j + 1]);
    out.push(a + (pos - j) * (b - a));
  }
  return out;
}
