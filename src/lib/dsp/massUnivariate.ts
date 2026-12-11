/**
 * Mass-univariate statistics for EEG: one test per channel × time (× frequency) point, and the
 * corrections for doing many of them.
 *
 * Conventions follow MNE-Python 1.13 (mne.stats) and statsmodels' multipletests, tested against
 * both (src/lib/dsp/__tests__/massUnivariate.test.ts):
 *  - data are X[observation][test], tests flattened; helpers below build the adjacency of a
 *    channel × time grid with index c·nTimes + t (channel-major, as data[c][t] elsewhere on the site);
 *  - t statistics without the "hat" variance adjustment (MNE's sigma = 0);
 *  - sign-flip permutations as mne.stats.permutation_cluster_1samp_test: exact (every sign
 *    pattern once, the observed one included) when nPermutations ≥ 2^(n − (tail = 0)); two-tailed
 *    p-values then agree with MNE exactly (one-tailed cluster p-values can differ by 1/2^n: see
 *    signFlips); otherwise random flips (seeded) whose p-values agree with MNE's only up to Monte
 *    Carlo error;
 *  - cluster statistic = sum of t over the cluster ("mass", MNE's t_power = 1) or the number of
 *    points ("extent", t_power = 0); positive and negative clusters are formed separately;
 *  - p-values count the observed statistic in the permutation distribution, as MNE.
 *
 * Point-wise t / cluster formation reuse src/lib/dsp/sourceAnalysis.ts (ttest1samp, findClusters).
 */
import { rng } from './random';
import { pTwoSided } from './stats';
import { findClusters, tQuantile, ttest1samp, type Cluster } from './sourceAnalysis';

export { findClusters, tQuantile, ttest1samp, type Cluster };

export type Tail = -1 | 0 | 1;
export type Adjacency = number[][];
export type Rows = ArrayLike<number>[];

/* ----------------------------------------------------------------------------------------------
 * Test statistics
 * -------------------------------------------------------------------------------------------- */

/** One-sample t of each test against 0 (alias of ttest1samp: X[observation][test]). */
export const tOneSample = (X: Rows): Float64Array => ttest1samp(X);

/** Paired t: one-sample t of A − B (same observations in the same order). */
export function tPaired(A: Rows, B: Rows): Float64Array {
  return ttest1samp(differences(A, B));
}

/** Row-wise differences A − B. */
export function differences(A: Rows, B: Rows): Float64Array[] {
  if (A.length !== B.length) throw new Error('paired data need the same number of observations');
  return A.map((a, i) => {
    const b = B[i];
    const d = new Float64Array(a.length);
    for (let j = 0; j < a.length; j++) d[j] = a[j] - b[j];
    return d;
  });
}

/**
 * Independent-samples t (pooled variance, as scipy.stats.ttest_ind and MNE's ttest_ind_no_p
 * with equal_var=True, sigma=0). Positive when A > B.
 */
export function tIndependent(A: Rows, B: Rows): Float64Array {
  const n1 = A.length;
  const n2 = B.length;
  const m = A[0].length;
  const t = new Float64Array(m);
  for (let j = 0; j < m; j++) {
    let s1 = 0;
    let s2 = 0;
    for (let i = 0; i < n1; i++) s1 += A[i][j];
    for (let i = 0; i < n2; i++) s2 += B[i][j];
    const m1 = s1 / n1;
    const m2 = s2 / n2;
    let q = 0;
    for (let i = 0; i < n1; i++) q += (A[i][j] - m1) ** 2;
    for (let i = 0; i < n2; i++) q += (B[i][j] - m2) ** 2;
    const sp2 = q / (n1 + n2 - 2);
    const se = Math.sqrt(sp2 * (1 / n1 + 1 / n2));
    t[j] = se > 0 ? (m1 - m2) / se : 0;
  }
  return t;
}

/** p-values of t statistics with df degrees of freedom; tail 0 two-sided, ±1 one-sided. */
export function tToP(t: ArrayLike<number>, df: number, tail: Tail = 0): Float64Array {
  const p = new Float64Array(t.length);
  for (let j = 0; j < t.length; j++) {
    const two = pTwoSided(Math.abs(t[j]), df);
    if (tail === 0) p[j] = two;
    else p[j] = tail * t[j] > 0 ? two / 2 : 1 - two / 2;
  }
  return p;
}

/** Critical |t| for a point-wise threshold p (two-sided when tail = 0, one-sided otherwise). */
export function tThreshold(p: number, df: number, tail: Tail = 0): number {
  return tQuantile(tail === 0 ? p : 2 * p, df);
}

/* ----------------------------------------------------------------------------------------------
 * Point-wise corrections (statsmodels.stats.multitest.multipletests conventions)
 * -------------------------------------------------------------------------------------------- */

export type CorrectionMethod = 'none' | 'bonferroni' | 'holm' | 'fdr_bh' | 'fdr_by';

export interface Corrected {
  /** Adjusted p-values (statsmodels' pvals_corrected). */
  pAdj: Float64Array;
  /** 1 where the null hypothesis is rejected at alpha (pAdj ≤ alpha). */
  reject: Uint8Array;
}

/** Indices sorting p ascending (stable). */
function argsort(p: ArrayLike<number>): number[] {
  return Array.from({ length: p.length }, (_, i) => i).sort((a, b) => p[a] - p[b] || a - b);
}

/**
 * Adjust p-values for multiple tests.
 *  - bonferroni: min(1, m·p);
 *  - holm: step-down, cumulative max of min(1, (m − k)·p₍ₖ₎) (k from 0);
 *  - fdr_bh: Benjamini–Hochberg, cumulative min from the top of m·p₍ₖ₎/(k+1) (valid under
 *    independence or positive dependence; MNE's fdr_correction method 'indep');
 *  - fdr_by: Benjamini–Yekutieli, BH × Σ 1/i (any dependence; MNE's method 'negcorr').
 */
export function correctP(p: ArrayLike<number>, method: CorrectionMethod, alpha = 0.05): Corrected {
  const m = p.length;
  const pAdj = new Float64Array(m);
  if (method === 'none') for (let i = 0; i < m; i++) pAdj[i] = p[i];
  else if (method === 'bonferroni') for (let i = 0; i < m; i++) pAdj[i] = Math.min(1, m * p[i]);
  else {
    const o = argsort(p);
    if (method === 'holm') {
      let run = 0;
      for (let k = 0; k < m; k++) {
        run = Math.max(run, Math.min(1, (m - k) * p[o[k]]));
        pAdj[o[k]] = run;
      }
    } else {
      let cm = 1;
      if (method === 'fdr_by') {
        cm = 0;
        for (let i = 1; i <= m; i++) cm += 1 / i;
      }
      let run = Infinity;
      for (let k = m - 1; k >= 0; k--) {
        run = Math.min(run, (cm * m * p[o[k]]) / (k + 1));
        pAdj[o[k]] = Math.min(1, run);
      }
    }
  }
  const reject = new Uint8Array(m);
  for (let i = 0; i < m; i++) reject[i] = pAdj[i] <= alpha ? 1 : 0;
  return { pAdj, reject };
}

export const bonferroni = (p: ArrayLike<number>, alpha = 0.05) => correctP(p, 'bonferroni', alpha);
export const holm = (p: ArrayLike<number>, alpha = 0.05) => correctP(p, 'holm', alpha);
export const fdrBH = (p: ArrayLike<number>, alpha = 0.05) => correctP(p, 'fdr_bh', alpha);
export const fdrBY = (p: ArrayLike<number>, alpha = 0.05) => correctP(p, 'fdr_by', alpha);

/* ----------------------------------------------------------------------------------------------
 * Sign-flip permutations
 * -------------------------------------------------------------------------------------------- */

export interface SignFlips {
  /** Sign patterns (±1 per observation), excluding the observed (all +1) pattern. */
  signs: Int8Array[];
  /** True when every distinct pattern is used once (an exact test). */
  exact: boolean;
  /** Size of the permutation distribution, the observed pattern included. */
  nPermutations: number;
}

/**
 * The sign patterns of a one-sample permutation test, as MNE's _get_1samp_orders. With tail 0 the
 * test is symmetric: flipping every sign gives the same |t|, so only half the patterns are distinct.
 * MNE's exact test then uses the 2^(n−1) − 1 patterns whose first sign is −1 (in binary order),
 * plus the observed one. Exact when nPermutations ≥ 2^(n − (tail = 0)).
 *
 * One-tailed exact tests: MNE (1.13) takes binary rows 1 … 2^n − 1, which repeats the observed
 * (all-plus) pattern and drops the all-minus one. Here every pattern except the observed is used
 * once (rows 1 … 2^n − 2, then row 0 last, so the order otherwise matches MNE's), so the observed counts once in H0. Max-|t| distributions are unaffected
 * (|t| is the same under a global flip); one-tailed cluster p-values can differ from MNE's by
 * 1/2^n, and whether MNE counts its duplicate depends on floating-point rounding.
 */
export function signFlips(n: number, nPermutations: number, tail: Tail = 0, seed = 0): SignFlips {
  const maxPerms = 2 ** (n - (tail === 0 ? 1 : 0)) - 1; // excluding the observed pattern
  if (nPermutations > maxPerms) {
    // MNE: bin_perm_rep(n)[1 : maxPerms + 1]: binary of s = 1..maxPerms, first observation most
    // significant; bit 1 → sign +1, bit 0 → sign −1.
    const signs: Int8Array[] = [];
    // One-tailed: rows 1 … 2^n − 2, then row 0 (all minus) in place of MNE's repeated observed.
    for (let r = 1; r <= maxPerms; r++) {
      const s = tail !== 0 && r === maxPerms ? 0 : r;
      const v = new Int8Array(n);
      for (let j = 0; j < n; j++) v[j] = (Math.floor(s / 2 ** (n - 1 - j)) % 2) * 2 - 1;
      signs.push(v);
    }
    return { signs, exact: true, nPermutations: maxPerms + 1 };
  }
  // Random distinct patterns (not the observed one, and with tail 0 not its mirror image).
  const rand = rng(seed);
  const seen = new Set<string>();
  const signs: Int8Array[] = [];
  while (signs.length < nPermutations - 1) {
    const v = new Int8Array(n);
    for (let j = 0; j < n; j++) v[j] = rand() < 0.5 ? -1 : 1;
    let key = Array.from(v, (x) => (x > 0 ? '1' : '0')).join('');
    if (tail === 0 && v[0] < 0) key = Array.from(v, (x) => (x > 0 ? '0' : '1')).join('');
    const allPlus = !key.includes('0');
    if (allPlus || seen.has(key)) continue;
    seen.add(key);
    signs.push(v);
  }
  return { signs, exact: false, nPermutations };
}

/** One-sample t for the sign pattern s, given Σx² per test (invariant under sign flips). */
export function signedT(X: Rows, signs: ArrayLike<number>, sumSq: ArrayLike<number>, out?: Float64Array): Float64Array {
  const n = X.length;
  const m = X[0].length;
  const t = out ?? new Float64Array(m);
  t.fill(0);
  for (let i = 0; i < n; i++) {
    const s = signs[i];
    const x = X[i];
    for (let j = 0; j < m; j++) t[j] += s * x[j];
  }
  for (let j = 0; j < m; j++) {
    const mean = t[j] / n;
    const v = (sumSq[j] - n * mean * mean) / (n - 1);
    t[j] = v > 0 ? mean / Math.sqrt(v / n) : 0;
  }
  return t;
}

export function sumOfSquares(X: Rows): Float64Array {
  const m = X[0].length;
  const ss = new Float64Array(m);
  for (const x of X) for (let j = 0; j < m; j++) ss[j] += x[j] * x[j];
  return ss;
}

/* ----------------------------------------------------------------------------------------------
 * Max-statistic (Westfall–Young single-step maxT) correction
 * -------------------------------------------------------------------------------------------- */

export interface MaxTResult {
  t: Float64Array;
  /** FWER-corrected p-value of each test. */
  p: Float64Array;
  /** Sorted max |t| of each permutation, observed included (as MNE's H0). */
  H0: Float64Array;
  /** True when every distinct sign pattern was used (an exact test). */
  exact: boolean;
}

/**
 * Sign-flip maxT test, as mne.stats.permutation_t_test(X, n_permutations, tail): the null
 * distribution is the largest |t| over all tests in each permutation, so each test's corrected
 * p-value is the share of permutations whose maximum reaches it. Adapts to correlation between
 * tests (correlated tests have a smaller maximum than independent ones).
 */
export function maxTTest1samp(X: Rows, opts: { nPermutations?: number; tail?: Tail; seed?: number } = {}): MaxTResult {
  const tail = opts.tail ?? 0;
  const { signs, exact } = signFlips(X.length, opts.nPermutations ?? 1024, tail, opts.seed ?? 0);
  const ss = sumOfSquares(X);
  const t = ttest1samp(X);
  const buf = new Float64Array(t.length);
  const maxAbs: number[] = [];
  for (const s of signs) {
    signedT(X, s, ss, buf);
    let mx = 0;
    for (let j = 0; j < buf.length; j++) if (Math.abs(buf[j]) > mx) mx = Math.abs(buf[j]);
    maxAbs.push(mx);
  }
  let mx0 = 0;
  for (let j = 0; j < t.length; j++) if (Math.abs(t[j]) > mx0) mx0 = Math.abs(t[j]);
  maxAbs.push(mx0);
  const H0 = Float64Array.from(maxAbs).sort();
  const p = new Float64Array(t.length);
  for (let j = 0; j < t.length; j++) {
    const v = tail === 0 ? Math.abs(t[j]) : tail * t[j];
    let k = 0;
    for (let q = 0; q < H0.length; q++) if (H0[q] >= v) k++;
    p[j] = k / H0.length;
  }
  return { t, p, H0, exact };
}

/** Percentile (0–100, linear interpolation as numpy's default) of a sorted array. */
export function percentileSorted(sorted: ArrayLike<number>, q: number): number {
  const n = sorted.length;
  if (!n) return NaN;
  const pos = (q / 100) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/* ----------------------------------------------------------------------------------------------
 * Adjacency
 * -------------------------------------------------------------------------------------------- */

/** Neighbours in a 1D series (t ± 1). */
export function timeAdjacency(nTimes: number): Adjacency {
  return Array.from({ length: nTimes }, (_, t) => [t - 1, t + 1].filter((u) => u >= 0 && u < nTimes));
}

/**
 * Channel × time grid, index c·nTimes + t: neighbours are the same channel at t ± 1 and the
 * neighbouring channels (chanAdj[c]) at the same time, as MNE's spatio-temporal clustering
 * (max_step = 1).
 */
export function gridAdjacency(nChan: number, nTimes: number, chanAdj: Adjacency): Adjacency {
  const adj: Adjacency = new Array(nChan * nTimes);
  for (let c = 0; c < nChan; c++)
    for (let t = 0; t < nTimes; t++) {
      const nb: number[] = [];
      if (t > 0) nb.push(c * nTimes + t - 1);
      if (t < nTimes - 1) nb.push(c * nTimes + t + 1);
      for (const d of chanAdj[c]) if (d !== c) nb.push(d * nTimes + t);
      adj[c * nTimes + t] = nb;
    }
  return adj;
}

/** Frequency × time grid, index f·nTimes + t, 4-neighbour (as scipy.ndimage.label's default). */
export function tfAdjacency(nFreqs: number, nTimes: number): Adjacency {
  const adj: Adjacency = new Array(nFreqs * nTimes);
  for (let f = 0; f < nFreqs; f++)
    for (let t = 0; t < nTimes; t++) {
      const nb: number[] = [];
      if (t > 0) nb.push(f * nTimes + t - 1);
      if (t < nTimes - 1) nb.push(f * nTimes + t + 1);
      if (f > 0) nb.push((f - 1) * nTimes + t);
      if (f < nFreqs - 1) nb.push((f + 1) * nTimes + t);
      adj[f * nTimes + t] = nb;
    }
  return adj;
}

/** Channel adjacency from an edge list [[a, b], …] (symmetric, no self-loops). */
export function adjacencyFromEdges(n: number, edges: [number, number][]): Adjacency {
  const s: Set<number>[] = Array.from({ length: n }, () => new Set<number>());
  for (const [a, b] of edges) {
    if (a === b) continue;
    s[a].add(b);
    s[b].add(a);
  }
  return s.map((x) => [...x].sort((a, b) => a - b));
}

/* ----------------------------------------------------------------------------------------------
 * Cluster-based permutation tests
 * -------------------------------------------------------------------------------------------- */

export type ClusterStatistic = 'mass' | 'extent';

export interface ClusterPermResult {
  /** Observed statistic per test. */
  t: Float64Array;
  /** Observed clusters; stat = sum of t (mass) or ± number of points (extent). */
  clusters: Cluster[];
  /** p-value of each cluster (share of permutations, observed included, whose largest cluster is at least as large). */
  pvals: number[];
  /** Largest cluster statistic (signed) of each permutation; H0[0] is the observed one (as MNE). */
  H0: Float64Array;
  exact: boolean;
}

export interface ClusterOpts {
  /** Cluster-forming threshold, as a magnitude |t| (e.g. tThreshold(0.05, n − 1, tail)); the sign is ignored. */
  threshold: number;
  adjacency: Adjacency;
  nPermutations?: number;
  tail?: Tail;
  seed?: number;
  statistic?: ClusterStatistic;
}

function clustersOf(t: ArrayLike<number>, thr: number, adj: Adjacency, tail: Tail, statistic: ClusterStatistic): Cluster[] {
  const cl = findClusters(t, Math.abs(thr), adj, tail); // a magnitude; MNE's negative tail −1 threshold also works
  if (statistic === 'extent') for (const c of cl) c.stat = Math.sign(c.stat) * c.idx.length;
  return cl;
}

function largest(cl: Cluster[], tail: Tail): number {
  // MNE keeps the cluster with the largest |stat| (signed); for one-tailed tests only that tail exists.
  let best = 0;
  for (const c of cl) if (Math.abs(c.stat) > Math.abs(best)) best = c.stat;
  void tail;
  return best;
}

function clusterPvals(clusters: Cluster[], H0: Float64Array, tail: Tail): number[] {
  return clusters.map((c) => {
    let k = 0;
    for (let q = 0; q < H0.length; q++) {
      const h = H0[q];
      if (tail === 0 ? Math.abs(h) >= Math.abs(c.stat) : tail === 1 ? h >= c.stat : h <= c.stat) k++;
    }
    return k / H0.length;
  });
}

/**
 * One-sample (or paired-difference) cluster permutation test, as
 * mne.stats.permutation_cluster_1samp_test / spatio_temporal_cluster_1samp_test with
 * stat_fun = ttest_1samp_no_p, step_down_p = 0. Whole observations have their sign flipped.
 * onPermutation, if given, receives each permutation's t-map and largest cluster (for animations).
 */
export function clusterPermTest1samp(
  X: Rows,
  opts: ClusterOpts & { onPermutation?: (t: Float64Array, maxStat: number, k: number) => void },
): ClusterPermResult {
  const tail = opts.tail ?? 0;
  const statistic = opts.statistic ?? 'mass';
  const { signs, exact } = signFlips(X.length, opts.nPermutations ?? 1024, tail, opts.seed ?? 0);
  const ss = sumOfSquares(X);
  const t = ttest1samp(X);
  const clusters = clustersOf(t, opts.threshold, opts.adjacency, tail, statistic);
  const H0 = new Float64Array(signs.length + 1);
  H0[0] = tail === 0 ? Math.abs(largest(clusters, tail)) : largest(clusters, tail); // as MNE
  const buf = new Float64Array(t.length);
  signs.forEach((s, k) => {
    signedT(X, s, ss, buf);
    H0[k + 1] = largest(clustersOf(buf, opts.threshold, opts.adjacency, tail, statistic), tail);
    opts.onPermutation?.(buf, H0[k + 1], k);
  });
  return { t, clusters, pvals: clusterPvals(clusters, H0, tail), H0, exact };
}

/**
 * Independent-samples cluster permutation test (labels shuffled between groups), as
 * mne.stats.permutation_cluster_test([A, B], stat_fun=ttest_ind_no_p, ...). The random label
 * permutations differ from MNE's, so p-values agree only up to Monte Carlo error.
 */
export function clusterPermTestInd(A: Rows, B: Rows, opts: ClusterOpts): ClusterPermResult {
  const tail = opts.tail ?? 0;
  const statistic = opts.statistic ?? 'mass';
  const nPerm = opts.nPermutations ?? 1024;
  const all = [...A, ...B];
  const n1 = A.length;
  const t = tIndependent(A, B);
  const clusters = clustersOf(t, opts.threshold, opts.adjacency, tail, statistic);
  const H0 = new Float64Array(nPerm);
  H0[0] = largest(clusters, tail);
  const rand = rng(opts.seed ?? 0);
  const idx = all.map((_, i) => i);
  for (let k = 1; k < nPerm; k++) {
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    const a = idx.slice(0, n1).map((i) => all[i]);
    const b = idx.slice(n1).map((i) => all[i]);
    H0[k] = largest(clustersOf(tIndependent(a, b), opts.threshold, opts.adjacency, tail, statistic), tail);
  }
  return { t, clusters, pvals: clusterPvals(clusters, H0, tail), H0, exact: false };
}
