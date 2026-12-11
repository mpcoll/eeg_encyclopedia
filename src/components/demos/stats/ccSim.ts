/**
 * Simulation engine of the compare-corrections arena: EEG-like group data over 28 channels × time
 * with planted effects of known extent, and eight ways of deciding which channel–time points are
 * significant.
 *
 * Noise: each simulated participant is a random Gaussian combination of the real between-participant
 * residuals of the ERP CORE N170 difference waves (participant − grand mean, 37 participants), scaled
 * by 1/√(N − 1). Its covariance over channels and time is then exactly the residuals' sample
 * covariance: real spatial and temporal correlation, real differences between channels in noise level.
 *
 * Effects are planted in units of each point's noise SD, so the shape's value is the effect size d_z
 * of a one-sample test at that point; the true effect is where the shape is non-zero.
 */
import { correctP, tToP } from '../../../lib/dsp/massUnivariate';
import { gaussian, rng } from '../../../lib/dsp/random';
import {
  findClusters,
  maxClusterMass,
  pFromNull,
  signFlips,
  spatioTemporalAdjacency,
  tfceScores,
  toGraph,
  ttest1samp,
  Workspace,
  type Graph,
} from '../../../lib/dsp/tfce';
import { tQuantile } from '../../../lib/dsp/sourceAnalysis';
import { chanTimeRows, ERPCORE_NEIGHBORS, type StDiff } from './tfShared';

export const CC_METHODS = ['none', 'bonferroni', 'holm', 'fdr_bh', 'maxT', 'clu05', 'clu001', 'tfce'] as const;
export type CcMethod = (typeof CC_METHODS)[number];
export const CC_LABEL: Record<CcMethod, string> = {
  none: 'Uncorrected',
  bonferroni: 'Bonferroni',
  holm: 'Holm',
  fdr_bh: 'BH-FDR',
  maxT: 'maxT',
  clu05: 'Cluster p<.05',
  clu001: 'Cluster p<.001',
  tfce: 'TFCE',
};

export type CcScenario = 'null' | 'brief' | 'long' | 'focal' | 'wide';
export const CC_SCENARIOS: { value: CcScenario; label: string; text: string }[] = [
  { value: 'null', label: 'none', text: 'no effect anywhere' },
  { value: 'brief', label: 'brief', text: 'd = 1.2 at PO8 (0.7 at P8, O2, PO4), 130–210 ms' },
  { value: 'long', label: 'long', text: 'd = 0.35 at 10 central and parietal channels, 100–500 ms' },
  { value: 'focal', label: 'focal', text: 'd = 0.8 at Pz only, 250–400 ms' },
  { value: 'wide', label: 'wide', text: 'd = 0.45 at all 28 channels, 200–400 ms' },
];

export interface NoiseModel {
  channels: string[];
  nCh: number;
  /** ms */
  times: number[];
  /** Residual rows (participant − mean), time-major t · nCh + c. */
  R: Float64Array[];
  /** Noise SD of a simulated participant at each point. */
  sd: Float64Array;
  G: Graph;
}

/** The arena's grid: 0–500 ms at 64 Hz (33 time points) × 28 channels = 924 tests. */
export function noiseModel(d: StDiff, tmaxS = 0.5, decim = 4): NoiseModel {
  const { X, times } = chanTimeRows(d, 0, tmaxS, decim);
  const N = X.length;
  const M = X[0].length;
  const mean = new Float64Array(M);
  for (const r of X) for (let j = 0; j < M; j++) mean[j] += r[j] / N;
  const R = X.map((r) => Float64Array.from(r, (v, j) => v - mean[j]));
  const sd = new Float64Array(M);
  for (const r of R) for (let j = 0; j < M; j++) sd[j] += r[j] * r[j];
  for (let j = 0; j < M; j++) sd[j] = Math.sqrt(sd[j] / (N - 1));
  const nCh = d.channels.length;
  return { channels: d.channels, nCh, times: times.map((v) => v * 1000), R, sd, G: toGraph(spatioTemporalAdjacency(times.length, ERPCORE_NEIGHBORS)) };
}

/** Hann taper between a and b (ms), with an optional flat top from a + ramp to b − ramp. */
function window(t: number, a: number, b: number, ramp?: number): number {
  if (t <= a || t >= b) return 0;
  if (ramp === undefined) return 0.5 * (1 - Math.cos((2 * Math.PI * (t - a)) / (b - a)));
  if (t < a + ramp) return 0.5 * (1 - Math.cos((Math.PI * (t - a)) / ramp));
  if (t > b - ramp) return 0.5 * (1 - Math.cos((Math.PI * (b - t)) / ramp));
  return 1;
}

/** Effect size d_z at each point (time-major) for a scenario. */
export function effectShape(nm: NoiseModel, s: CcScenario): Float64Array {
  const out = new Float64Array(nm.times.length * nm.nCh);
  const ch = (names: string[], w: number) => names.map((n) => [nm.channels.indexOf(n), w] as const);
  let space: (readonly [number, number])[] = [];
  let time: (t: number) => number = () => 0;
  let d = 0;
  if (s === 'brief') {
    space = [...ch(['PO8'], 1), ...ch(['P8', 'O2', 'PO4'], 0.7)];
    time = (t) => window(t, 130, 210);
    d = 1.2;
  } else if (s === 'long') {
    space = ch(['FCz', 'C3', 'Cz', 'C4', 'CPz', 'P3', 'Pz', 'P4', 'PO3', 'PO4'], 1);
    time = (t) => window(t, 100, 500.01, 60);
    d = 0.35;
  } else if (s === 'focal') {
    space = ch(['Pz'], 1);
    time = (t) => window(t, 250, 400);
    d = 0.8;
  } else if (s === 'wide') {
    space = nm.channels.map((_, c) => [c, 1] as const);
    time = (t) => window(t, 200, 400);
    d = 0.45;
  }
  nm.times.forEach((t, k) => {
    const w = time(t);
    if (w > 0) for (const [c, sw] of space) out[k * nm.nCh + c] = d * w * sw;
  });
  return out;
}

/** One simulated experiment: n participants' data (time-major rows). */
export function simulate(nm: NoiseModel, shape: Float64Array, amp: number, n: number, seed: number): Float64Array[] {
  const rand = rng(seed);
  const g = gaussian(rand);
  const K = nm.R.length;
  const M = nm.sd.length;
  const scale = 1 / Math.sqrt(K - 1);
  return Array.from({ length: n }, () => {
    const x = new Float64Array(M);
    for (let k = 0; k < K; k++) {
      const w = g() * scale;
      const r = nm.R[k];
      for (let j = 0; j < M; j++) x[j] += w * r[j];
    }
    for (let j = 0; j < M; j++) x[j] += amp * shape[j] * nm.sd[j];
    return x;
  });
}

export interface CcOptions {
  nPerm: number;
  /** TFCE step (start 0, E = 0.5, H = 2). */
  step: number;
  seed: number;
}

/**
 * Incremental version of correctAll, for running the permutations in batches: call run(k0, k1) for
 * consecutive ranges of 0..total, then masks().
 */
export function corrector(X: Float64Array[], G: Graph, opts: CcOptions, ws?: Workspace) {
  const n = X.length;
  const M = X[0].length;
  const W = ws ?? new Workspace(M);
  const t = ttest1samp(X);
  const p = tToP(t, n - 1, 0);
  const thr05 = tQuantile(0.05, n - 1);
  const thr001 = tQuantile(0.001, n - 1);
  const tf = { start: 0, step: opts.step, tail: 0 as const };
  const flips = signFlips(n, opts.nPerm, 0, opts.seed);
  const P = flips.length + 1;
  const hT = new Float64Array(P);
  const h05 = new Float64Array(P);
  const h001 = new Float64Array(P);
  const hTf = new Float64Array(P);
  const tfObs = tfceScores(t, G, tf, W);
  const fill = (k: number, tt: Float64Array, sc: Float64Array) => {
    let m = 0;
    for (let j = 0; j < M; j++) m = Math.max(m, Math.abs(tt[j]));
    hT[k] = m;
    h05[k] = Math.abs(maxClusterMass(tt, G, thr05, 0, W));
    h001[k] = Math.abs(maxClusterMass(tt, G, thr001, 0, W));
    let s = 0;
    for (let j = 0; j < M; j++) if (sc[j] > s) s = sc[j];
    hTf[k] = s;
  };
  fill(0, t, tfObs);
  const run = (k0: number, k1: number) => {
    for (let k = k0; k < Math.min(k1, flips.length); k++) {
      const tp = ttest1samp(X, flips[k]);
      fill(k + 1, tp, tfceScores(tp, G, tf, W));
    }
  };
  const masks = (): Record<CcMethod, Uint8Array> & { fdr_by: Uint8Array } => {
    const below = (pv: Float64Array) => Uint8Array.from(pv, (v) => (v < 0.05 ? 1 : 0));
    const clusterMask = (thr: number, h: Float64Array) => {
      const mask = new Uint8Array(M);
      const cl = findClusters(t, G, thr, 0);
      const pc = pFromNull(cl.map((c) => Math.abs(c.mass)), h, 1);
      cl.forEach((c, i) => {
        if (pc[i] < 0.05) for (const j of c.indices) mask[j] = 1;
      });
      return mask;
    };
    return {
      none: below(p),
      bonferroni: correctP(p, 'bonferroni').reject,
      holm: correctP(p, 'holm').reject,
      fdr_bh: correctP(p, 'fdr_bh').reject,
      fdr_by: correctP(p, 'fdr_by').reject,
      maxT: below(pFromNull(Float64Array.from(t, Math.abs), hT, 1)),
      clu05: clusterMask(thr05, h05),
      clu001: clusterMask(thr001, h001),
      tfce: below(pFromNull(tfObs, hTf, 1)),
    };
  };
  return { t, total: flips.length, run, masks, thresholds: { thr05, thr001 } };
}

/** Significant points (1/0) of every method for one experiment; the permutations are shared. */
export function correctAll(X: Float64Array[], G: Graph, opts: CcOptions, ws?: Workspace): Record<CcMethod, Uint8Array> {
  const c = corrector(X, G, opts, ws);
  c.run(0, c.total);
  return c.masks();
}

export interface CcTally {
  experiments: number;
  /** Experiments with any significant point outside the true effect. */
  anyFalse: number;
  /** Experiments with any significant point inside the true effect. */
  anyTrue: number;
  /** Sum over experiments of the fraction of the true effect found. */
  sensSum: number;
  /** Sum and count of the false discovery proportion over experiments with a discovery. */
  fdpSum: number;
  nDisc: number;
  /** Experiments with a discovery whose first significant time precedes the true onset. */
  early: number;
  /** Sum of significant points outside the true effect. */
  spillSum: number;
}

export const emptyTally = (): CcTally => ({ experiments: 0, anyFalse: 0, anyTrue: 0, sensSum: 0, fdpSum: 0, nDisc: 0, early: 0, spillSum: 0 });

/** Add one experiment's mask to a tally. truthOnset: first time index of the effect (−1 if none). */
export function tally(t: CcTally, mask: Uint8Array, truth: Float64Array, nCh: number, truthOnset: number): void {
  let tp = 0;
  let fp = 0;
  let nTrue = 0;
  let first = Infinity;
  for (let j = 0; j < mask.length; j++) {
    const isT = truth[j] > 0;
    if (isT) nTrue++;
    if (!mask[j]) continue;
    if (isT) tp++;
    else fp++;
    first = Math.min(first, Math.floor(j / nCh));
  }
  t.experiments++;
  if (fp > 0) t.anyFalse++;
  if (tp > 0) t.anyTrue++;
  if (nTrue > 0) t.sensSum += tp / nTrue;
  t.spillSum += fp;
  if (tp + fp > 0) {
    t.nDisc++;
    t.fdpSum += fp / (tp + fp);
    if (truthOnset >= 0 && first < truthOnset) t.early++;
  }
}

export function onsetIndex(truth: Float64Array, nCh: number): number {
  for (let j = 0; j < truth.length; j++) if (truth[j] > 0) return Math.floor(j / nCh);
  return -1;
}
