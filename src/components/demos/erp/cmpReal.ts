/**
 * Real-data computations for the compare-erp-measures page: ERP CORE P3 single trials at Pz
 * (accepted trials only), scored on the rare − frequent difference wave in 300–600 ms. For each
 * measure: the group mean, the standardized measurement error estimated by bootstrapping trials
 * (bSME; Luck et al., 2021) aggregated as RMS over participants, split-half reliability with the
 * Spearman–Brown correction (averaged over random splits), the reliability implied by the SME, and
 * the effect size d_z of the amplitude measures. Pure functions, so that they can be tested in Node.
 */
import { rng } from '../../../lib/dsp/random';
import { lowpassInPlace } from './cmpSim';
import { MEASURES, mean, pearson, rms, sd, spearmanBrown, type Win } from './cmpMeasures';

export const REAL_WIN: Win = { t0: 0.3, t1: 0.6 };

/** Scores computed on the difference wave, plus the difference of the two parents' peaks. */
export type RealMeasureId = 'mean' | 'peak' | 'peakParents' | 'peakLat' | 'fal';
export const REAL_MEASURES: RealMeasureId[] = ['mean', 'peak', 'peakParents', 'peakLat', 'fal'];
export const REAL_LABELS: Record<RealMeasureId, string> = {
  mean: 'Mean amplitude',
  peak: 'Peak amplitude',
  peakParents: 'Peak(rare) − peak(frequent)',
  peakLat: 'Peak latency',
  fal: '50% area latency',
};
export const realKind = (id: RealMeasureId) => (id === 'peakLat' || id === 'fal' ? 'latency' : 'amplitude');

export interface RealSubject {
  rare: Float64Array[];
  frequent: Float64Array[];
}

export interface RealOptions {
  /** Rare trials per participant (Infinity: all accepted). Frequent trials: 4 × as many, or all. */
  nRare: number;
  /** Low-pass the averages at 20 Hz. */
  lowpass: boolean;
  seed: number;
  /** Bootstrap resamples for the bSME and random splits for the split-half reliability. */
  nBoot: number;
  nSplits: number;
  /** Random relabellings of the trials for the no-difference check. */
  nShuffles: number;
}

export interface RealRow {
  id: RealMeasureId;
  groupMean: number;
  groupSd: number;
  /** RMS over participants of the bootstrapped SME. */
  rmsSme: number;
  /** Mean over random splits of the Spearman–Brown-corrected split-half correlation. */
  splitHalf: number;
  /** 1 − mean(SME²) / observed variance across participants. */
  smeRel: number;
  /** Mean / SD across participants (amplitude measures only). */
  dz: number;
  /** Group mean when each participant's trials are randomly reassigned to the two conditions. */
  shuffled: number;
  /** Mean squared SME and observed variance across participants. */
  msSme: number;
  varObs: number;
}

/** k distinct elements, drawn at random (partial Fisher–Yates). */
function sample<T>(a: T[], k: number, rand: () => number): T[] {
  const b = a.slice();
  const m = Math.min(k, b.length);
  for (let i = 0; i < m; i++) {
    const j = i + Math.floor(rand() * (b.length - i));
    [b[i], b[j]] = [b[j], b[i]];
  }
  return b.slice(0, m);
}

function average(trials: Float64Array[], idx: ArrayLike<number>, n: number): Float64Array {
  const y = new Float64Array(n);
  for (let k = 0; k < idx.length; k++) {
    const x = trials[idx[k]];
    for (let i = 0; i < n; i++) y[i] += x[i];
  }
  for (let i = 0; i < n; i++) y[i] /= idx.length;
  return y;
}

/** Low-pass (optional) and re-baseline (−200 to 0 ms) an average in place. */
function finishReal(y: Float64Array, times: Float64Array, sfreq: number, lowpass: boolean): Float64Array {
  if (lowpass) lowpassInPlace(y, 20, sfreq);
  let b = 0;
  let nb = 0;
  for (let i = 0; i < y.length; i++)
    if (times[i] <= 1e-9) {
      b += y[i];
      nb++;
    }
  b /= nb;
  for (let i = 0; i < y.length; i++) y[i] -= b;
  return y;
}

/** All scores of one pair of averages. */
export function scorePair(rare: Float64Array, freq: Float64Array, times: Float64Array): Record<RealMeasureId, number> {
  const d = rare.map((v, i) => v - freq[i]);
  return {
    mean: MEASURES.mean.f(d, times, REAL_WIN),
    peak: MEASURES.peak.f(d, times, REAL_WIN),
    peakParents: MEASURES.peak.f(rare, times, REAL_WIN) - MEASURES.peak.f(freq, times, REAL_WIN),
    peakLat: MEASURES.peakLat.f(d, times, REAL_WIN),
    fal: MEASURES.fal.f(d, times, REAL_WIN),
  };
}

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

export interface RealResult {
  rows: RealRow[];
  /** Grand averages of the subsampled data: rare, frequent, difference. */
  grand: { rare: Float64Array; frequent: Float64Array; diff: Float64Array };
  /** Trials per participant actually used (min–max) for each condition. */
  nUsed: { rare: [number, number]; frequent: [number, number] };
  /** Per-participant scores (with all the selected trials) for each measure. */
  scores: Record<RealMeasureId, number[]>;
  /** Per-participant mean score with shuffled labels. */
  shuffled: Record<RealMeasureId, number[]>;
}

export function analyzeReal(subjects: RealSubject[], times: Float64Array, sfreq: number, o: RealOptions): RealResult {
  const nT = times.length;
  const rand = rng(7919 * o.seed + 13);
  const ids = REAL_MEASURES;
  const scores = Object.fromEntries(ids.map((id) => [id, [] as number[]])) as Record<RealMeasureId, number[]>;
  const smes = Object.fromEntries(ids.map((id) => [id, [] as number[]])) as Record<RealMeasureId, number[]>;
  const shuffled = Object.fromEntries(ids.map((id) => [id, [] as number[]])) as Record<RealMeasureId, number[]>;
  // halves[split][id][subject] for the two halves
  const halfA = range(o.nSplits).map(() => Object.fromEntries(ids.map((id) => [id, [] as number[]])) as Record<RealMeasureId, number[]>);
  const halfB = range(o.nSplits).map(() => Object.fromEntries(ids.map((id) => [id, [] as number[]])) as Record<RealMeasureId, number[]>);
  const grand = { rare: new Float64Array(nT), frequent: new Float64Array(nT), diff: new Float64Array(nT) };
  const nR: number[] = [];
  const nF: number[] = [];

  for (const s of subjects) {
    const ri = sample(range(s.rare.length), o.nRare, rand);
    const fi = sample(range(s.frequent.length), Number.isFinite(o.nRare) ? 4 * o.nRare : Infinity, rand);
    nR.push(ri.length);
    nF.push(fi.length);
    const avgR = finishReal(average(s.rare, ri, nT), times, sfreq, o.lowpass);
    const avgF = finishReal(average(s.frequent, fi, nT), times, sfreq, o.lowpass);
    for (let i = 0; i < nT; i++) {
      grand.rare[i] += avgR[i] / subjects.length;
      grand.frequent[i] += avgF[i] / subjects.length;
      grand.diff[i] += (avgR[i] - avgF[i]) / subjects.length;
    }
    const sc = scorePair(avgR, avgF, times);
    for (const id of ids) scores[id].push(sc[id]);

    // Bootstrap: resample each condition's trials with replacement, same numbers of trials
    const boot = Object.fromEntries(ids.map((id) => [id, [] as number[]])) as Record<RealMeasureId, number[]>;
    const bi = new Int32Array(ri.length);
    const bf = new Int32Array(fi.length);
    for (let b = 0; b < o.nBoot; b++) {
      for (let k = 0; k < bi.length; k++) bi[k] = ri[Math.floor(rand() * ri.length)];
      for (let k = 0; k < bf.length; k++) bf[k] = fi[Math.floor(rand() * fi.length)];
      const r = finishReal(average(s.rare, bi, nT), times, sfreq, o.lowpass);
      const f = finishReal(average(s.frequent, bf, nT), times, sfreq, o.lowpass);
      const bs = scorePair(r, f, times);
      for (const id of ids) if (Number.isFinite(bs[id])) boot[id].push(bs[id]);
    }
    for (const id of ids) smes[id].push(boot[id].length > 2 ? sd(boot[id]) : NaN);

    // No true difference: reassign the selected trials to the two conditions at random, same numbers
    const pooled = [...ri.map((i) => s.rare[i]), ...fi.map((i) => s.frequent[i])];
    const sh = Object.fromEntries(ids.map((id) => [id, [] as number[]])) as Record<RealMeasureId, number[]>;
    for (let k = 0; k < o.nShuffles; k++) {
      const p = sample(range(pooled.length), pooled.length, rand);
      const a = scorePair(
        finishReal(average(pooled, p.slice(0, ri.length), nT), times, sfreq, o.lowpass),
        finishReal(average(pooled, p.slice(ri.length), nT), times, sfreq, o.lowpass),
        times,
      );
      for (const id of ids) if (Number.isFinite(a[id])) sh[id].push(a[id]);
    }
    for (const id of ids) shuffled[id].push(sh[id].length ? mean(sh[id]) : NaN);

    // Random split halves of each condition
    for (let k = 0; k < o.nSplits; k++) {
      const pr = sample(ri, ri.length, rand);
      const pf = sample(fi, fi.length, rand);
      const hr = Math.floor(pr.length / 2);
      const hf = Math.floor(pf.length / 2);
      const a = scorePair(
        finishReal(average(s.rare, pr.slice(0, hr), nT), times, sfreq, o.lowpass),
        finishReal(average(s.frequent, pf.slice(0, hf), nT), times, sfreq, o.lowpass),
        times,
      );
      const b = scorePair(
        finishReal(average(s.rare, pr.slice(hr, 2 * hr), nT), times, sfreq, o.lowpass),
        finishReal(average(s.frequent, pf.slice(hf, 2 * hf), nT), times, sfreq, o.lowpass),
        times,
      );
      for (const id of ids) {
        halfA[k][id].push(a[id]);
        halfB[k][id].push(b[id]);
      }
    }
  }

  const rows: RealRow[] = ids.map((id) => {
    const v = scores[id];
    const ok = v.map((x, i) => Number.isFinite(x) && Number.isFinite(smes[id][i]));
    const vv = v.filter((_, i) => ok[i]);
    const ss = smes[id].filter((_, i) => ok[i]);
    const varObs = sd(vv) ** 2;
    const shs = range(o.nSplits).map((k) => {
      const a: number[] = [];
      const b: number[] = [];
      halfA[k][id].forEach((x, i) => {
        const y = halfB[k][id][i];
        if (Number.isFinite(x) && Number.isFinite(y)) {
          a.push(x);
          b.push(y);
        }
      });
      return spearmanBrown(pearson(a, b));
    });
    return {
      id,
      groupMean: mean(vv),
      groupSd: sd(vv),
      rmsSme: rms(ss),
      splitHalf: mean(shs.filter(Number.isFinite)),
      smeRel: 1 - mean(ss.map((x) => x * x)) / varObs,
      dz: realKind(id) === 'amplitude' ? mean(vv) / sd(vv) : NaN,
      shuffled: o.nShuffles > 0 ? mean(shuffled[id].filter(Number.isFinite)) : NaN,
      msSme: mean(ss.map((x) => x * x)),
      varObs,
    };
  });
  const mm = (a: number[]): [number, number] => [Math.min(...a), Math.max(...a)];
  return { rows, grand, nUsed: { rare: mm(nR), frequent: mm(nF) }, scores, shuffled };
}

/**
 * Reliability implied by the SME for several numbers of rare trials: Var_true / (Var_true + MS(SME_N)),
 * with the true-score variance estimated once from all trials as Var_obs − MS(SME) (Luck et al., 2021).
 */
export function reliabilityCurve(subjects: RealSubject[], times: Float64Array, sfreq: number, ns: number[], lowpass: boolean, seed: number, nBoot: number) {
  const all = analyzeReal(subjects, times, sfreq, { nRare: Infinity, lowpass, seed, nBoot, nSplits: 0, nShuffles: 0 });
  const vTrue = Object.fromEntries(all.rows.map((r) => [r.id, Math.max(0, r.varObs - r.msSme)])) as Record<RealMeasureId, number>;
  return ns.map((n) => {
    const r = analyzeReal(subjects, times, sfreq, { nRare: n, lowpass, seed, nBoot, nSplits: 0, nShuffles: 0 });
    return Object.fromEntries(r.rows.map((row) => [row.id, vTrue[row.id] / (vTrue[row.id] + row.msSme)])) as Record<RealMeasureId, number>;
  });
}
