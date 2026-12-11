/**
 * Threshold-free cluster enhancement (TFCE; Smith & Nichols 2009) and cluster-mass permutation
 * tests on a graph of tests (time points, or channels × time), written to reproduce MNE-Python's
 * mne.stats.permutation_cluster_1samp_test exactly:
 *
 * - the statistic is the one-sample t (mean / (sd / √n), sd with n − 1);
 * - TFCE is MNE's Riemann sum: thresholds h_k = start + k·step for h_k < max|t|, and each point
 *   gains (h_k^H · Δh_k) · e^E for the cluster of extent e (number of points) it belongs to at
 *   h_k, with Δh_0 = |h_0| (so a start of 0 adds nothing for the first step) and
 *   Δh_k = |h_k − h_{k−1}|; with tail 0 the positive and negative clusters are scored alike;
 * - every point is its own "cluster" when TFCE is used, so its p-value is the fraction of the
 *   permutation distribution of the maximum score (the observed maximum included) that reaches
 *   its score;
 * - cluster masses are sums of t inside clusters of supra-threshold points;
 * - with nPermutations = 'all' (or more than the number of distinct sign flips), every sign flip
 *   is used, in MNE's set: for a two-sided test the flips that leave participant 1 positive
 *   (2^(n−1) − 1 of them, plus the observed data), for a one-sided test every flip except "all
 *   negative" (MNE's enumeration includes the unflipped data a second time). Otherwise flips are
 *   drawn without repetition from this site's seeded generator, so p-values differ from MNE's
 *   random ones within Monte Carlo error.
 *
 * Tests are indexed 0..N−1; adjacency is a list of neighbours per test. For channels × time the
 * index is t · nChannels + c, as in MNE's participants × times × channels arrays.
 */

import { rng as makeRng } from './random';

export type Tail = 0 | 1 | -1;

export interface TfceOptions {
  /** First threshold (≥ 0; MNE's threshold['start']). Default 0. */
  start?: number;
  /** Threshold step (> 0; MNE's threshold['step']). Default 0.1. */
  step?: number;
  /** Extent exponent E (MNE's e_power). Default 0.5. */
  E?: number;
  /** Height exponent H (MNE's h_power). Default 2. */
  H?: number;
  /** 0 two-sided, 1 positive, −1 negative. Default 0. */
  tail?: Tail;
}

/** Neighbours of each time point on a line of n points. */
export function timeAdjacency(n: number): number[][] {
  return Array.from({ length: n }, (_, i) => {
    const out: number[] = [];
    if (i > 0) out.push(i - 1);
    if (i < n - 1) out.push(i + 1);
    return out;
  });
}

/**
 * Channels × time adjacency, index t · nCh + c: spatial neighbours at the same time point and the
 * same channel at the neighbouring time points (MNE's spatio-temporal adjacency with max_step 1).
 */
export function spatioTemporalAdjacency(nTimes: number, chNeighbors: number[][]): number[][] {
  const nCh = chNeighbors.length;
  const out: number[][] = [];
  for (let t = 0; t < nTimes; t++) {
    for (let c = 0; c < nCh; c++) {
      const nb: number[] = [];
      if (t > 0) nb.push((t - 1) * nCh + c);
      for (const d of chNeighbors[c]) nb.push(t * nCh + d);
      if (t < nTimes - 1) nb.push((t + 1) * nCh + c);
      out.push(nb);
    }
  }
  return out;
}

/** Compact adjacency (CSR) for fast traversal. */
export interface Graph {
  n: number;
  ptr: Int32Array;
  idx: Int32Array;
}

export function toGraph(neighbors: number[][]): Graph {
  const n = neighbors.length;
  const ptr = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) ptr[i + 1] = ptr[i] + neighbors[i].length;
  const idx = new Int32Array(ptr[n]);
  for (let i = 0; i < n; i++) idx.set(neighbors[i], ptr[i]);
  return { n, ptr, idx };
}

function asGraph(g: Graph | number[][]): Graph {
  return Array.isArray(g) ? toGraph(g) : g;
}

/** One-sample t of each test (columns) across participants (rows), as MNE's ttest_1samp_no_p. */
export function ttest1samp(X: ArrayLike<number>[], signs?: ArrayLike<number>): Float64Array {
  const n = X.length;
  const m = X[0].length;
  const s1 = new Float64Array(m);
  const s2 = new Float64Array(m);
  for (let k = 0; k < n; k++) {
    const x = X[k];
    const sg = signs ? signs[k] : 1;
    for (let j = 0; j < m; j++) {
      const v = sg * x[j];
      s1[j] += v;
      s2[j] += v * v;
    }
  }
  const t = new Float64Array(m);
  for (let j = 0; j < m; j++) {
    const mean = s1[j] / n;
    const v = (s2[j] - n * mean * mean) / (n - 1);
    t[j] = mean / Math.sqrt(Math.max(v, 0) / n);
  }
  return t;
}

/** The thresholds MNE uses: np.arange(start, stop, step) with stop = the most extreme statistic. */
export function tfceThresholds(stat: ArrayLike<number>, start: number, step: number, tail: Tail): number[] {
  let stop = 0;
  for (let i = 0; i < stat.length; i++) {
    const v = stat[i];
    if (!Number.isFinite(v)) continue;
    const a = tail === 0 ? Math.abs(v) : tail === 1 ? v : -v;
    if (a > stop) stop = a;
  }
  const n = Math.max(0, Math.ceil((stop - start) / step));
  return Array.from({ length: n }, (_, k) => start + k * step);
}

/**
 * Connected components of the points where pred(i) is true, as arrays of test indices
 * (each sorted by discovery order).
 */
export function components(g: Graph | number[][], pred: (i: number) => boolean): number[][] {
  const G = asGraph(g);
  const seen = new Uint8Array(G.n);
  const out: number[][] = [];
  const queue = new Int32Array(G.n);
  for (let s = 0; s < G.n; s++) {
    if (seen[s] || !pred(s)) continue;
    let head = 0;
    let tailQ = 0;
    queue[tailQ++] = s;
    seen[s] = 1;
    const comp: number[] = [];
    while (head < tailQ) {
      const i = queue[head++];
      comp.push(i);
      for (let e = G.ptr[i]; e < G.ptr[i + 1]; e++) {
        const j = G.idx[e];
        if (!seen[j] && pred(j)) {
          seen[j] = 1;
          queue[tailQ++] = j;
        }
      }
    }
    out.push(comp);
  }
  return out;
}

/** Reusable buffers so that thousands of permutations allocate nothing. */
class Workspace {
  stamp: Int32Array;
  queue: Int32Array;
  order: Int32Array;
  stampValue = 0;
  constructor(n: number) {
    this.stamp = new Int32Array(n);
    this.queue = new Int32Array(n);
    this.order = new Int32Array(n);
  }
}

/**
 * TFCE scores (unsigned, as MNE's cluster_stats; multiply by the sign of the statistic for MNE's
 * t_obs) for one statistic map.
 */
export function tfceScores(stat: ArrayLike<number>, g: Graph | number[][], opts: TfceOptions = {}, ws?: Workspace): Float64Array {
  const G = asGraph(g);
  const start = opts.start ?? 0;
  const step = opts.step ?? 0.1;
  const E = opts.E ?? 0.5;
  const H = opts.H ?? 2;
  const tail: Tail = opts.tail ?? 0;
  const n = G.n;
  const W = ws ?? new Workspace(n);
  const scores = new Float64Array(n);
  // Work on a = the statistic in the direction(s) tested; sort points by |a| descending so that the
  // supra-threshold points at each height are a prefix of `order`.
  const a = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const v = stat[i];
    a[i] = !Number.isFinite(v) ? 0 : tail === 0 ? v : tail === 1 ? v : -v;
  }
  const absA = new Float64Array(n);
  for (let i = 0; i < n; i++) absA[i] = tail === 0 ? Math.abs(a[i]) : a[i];
  const order = W.order;
  for (let i = 0; i < n; i++) order[i] = i;
  const ord = Array.from(order.subarray(0, n)).sort((p, q) => absA[q] - absA[p]);
  const thresholds = tfceThresholds(stat, start, step, tail);
  const comp: number[] = [];
  for (let k = 0; k < thresholds.length; k++) {
    const h = thresholds[k];
    const dh = k === 0 ? Math.abs(h) : Math.abs(h - thresholds[k - 1]);
    const hw = Math.pow(Math.abs(h), H) * dh;
    if (hw === 0) continue;
    // Each sign separately for a two-sided test (MNE scores x > h and x < −h as separate clusters).
    for (let sgn = 1; sgn >= (tail === 0 ? -1 : 1); sgn -= 2) {
      W.stampValue++;
      const st = W.stampValue;
      for (let r = 0; r < n; r++) {
        const s = ord[r];
        if (!(absA[s] > h)) break;
        if (tail === 0 ? !(sgn * a[s] > h) : false) continue;
        if (W.stamp[s] === st) continue;
        // flood fill the component of s among points with sgn·a > h
        let head = 0;
        let tq = 0;
        W.queue[tq++] = s;
        W.stamp[s] = st;
        comp.length = 0;
        while (head < tq) {
          const i = W.queue[head++];
          comp.push(i);
          for (let e = G.ptr[i]; e < G.ptr[i + 1]; e++) {
            const j = G.idx[e];
            if (W.stamp[j] !== st && sgn * a[j] > h) {
              W.stamp[j] = st;
              W.queue[tq++] = j;
            }
          }
        }
        const add = hw * Math.pow(comp.length, E);
        for (const i of comp) scores[i] += add;
      }
    }
  }
  return scores;
}

/**
 * How the TFCE score of one point builds up: for each threshold h_k, the extent of the cluster
 * containing the point (0 once h_k reaches its statistic) and the score added, e^E · h^H · Δh.
 * The contributions sum to tfceScores(...)[index].
 */
export function tfceProfile(stat: ArrayLike<number>, g: Graph | number[][], index: number, opts: TfceOptions = {}): { h: number[]; extent: number[]; contribution: number[] } {
  const G = asGraph(g);
  const start = opts.start ?? 0;
  const step = opts.step ?? 0.1;
  const E = opts.E ?? 0.5;
  const H = opts.H ?? 2;
  const tail: Tail = opts.tail ?? 0;
  const thresholds = tfceThresholds(stat, start, step, tail);
  const sgn = tail === 0 ? Math.sign(stat[index]) || 1 : tail;
  const extent: number[] = [];
  const contribution: number[] = [];
  thresholds.forEach((h, k) => {
    const dh = k === 0 ? Math.abs(h) : Math.abs(h - thresholds[k - 1]);
    let e = 0;
    if (sgn * stat[index] > h) {
      const comp = components(G, (i) => sgn * stat[i] > h).find((c) => c.includes(index));
      e = comp ? comp.length : 0;
    }
    extent.push(e);
    contribution.push(e > 0 ? Math.pow(e, E) * Math.pow(Math.abs(h), H) * dh : 0);
  });
  return { h: thresholds, extent, contribution };
}

export interface Cluster {
  /** Test indices in the cluster, sorted. */
  indices: number[];
  /** Sum of the statistic over the cluster (signed). */
  mass: number;
  /** +1 or −1. */
  sign: 1 | -1;
}

/** Clusters of points beyond ±threshold (tail 0), > threshold (1) or < −threshold (−1). */
export function findClusters(stat: ArrayLike<number>, g: Graph | number[][], threshold: number, tail: Tail = 0): Cluster[] {
  const out: Cluster[] = [];
  const signs: (1 | -1)[] = tail === 0 ? [1, -1] : tail === 1 ? [1] : [-1];
  for (const sg of signs) {
    for (const c of components(g, (i) => sg * stat[i] > threshold)) {
      let mass = 0;
      for (const i of c) mass += stat[i];
      out.push({ indices: c.slice().sort((p, q) => p - q), mass, sign: sg });
    }
  }
  return out;
}

/** Signed mass of the cluster with the largest |mass| (0 if no point passes), as MNE's null distribution. */
export function maxClusterMass(stat: ArrayLike<number>, G: Graph, threshold: number, tail: Tail, W: Workspace): number {
  const n = G.n;
  let best = 0;
  const signs = tail === 0 ? [1, -1] : tail === 1 ? [1] : [-1];
  for (const sg of signs) {
    W.stampValue++;
    const st = W.stampValue;
    for (let s = 0; s < n; s++) {
      if (W.stamp[s] === st || !(sg * stat[s] > threshold)) continue;
      let head = 0;
      let tq = 0;
      W.queue[tq++] = s;
      W.stamp[s] = st;
      let mass = 0;
      while (head < tq) {
        const i = W.queue[head++];
        mass += stat[i];
        for (let e = G.ptr[i]; e < G.ptr[i + 1]; e++) {
          const j = G.idx[e];
          if (W.stamp[j] !== st && sg * stat[j] > threshold) {
            W.stamp[j] = st;
            W.queue[tq++] = j;
          }
        }
      }
      if (Math.abs(mass) > Math.abs(best)) best = mass;
    }
  }
  return best;
}

/**
 * Sign vectors (±1 per participant) for a permutation test. The observed data are not in the list;
 * they are added to the null distribution separately, as MNE does.
 *
 * If nPermutations exceeds the number of distinct flips (2^(n−1) − 1 for a two-sided test,
 * 2^n − 1 for a one-sided one) or is 'all', every flip is returned, in MNE's exact set: for
 * tail 0 the flips that negate participant 1, for tails ±1 every flip except "all negative" (so
 * the unflipped data appear a second time, as in MNE). Otherwise nPermutations − 1 distinct
 * random flips are drawn from the seeded generator (MNE draws its own, so its p-values differ
 * from these within Monte Carlo error). Note that MNE's n_permutations='all' draws all but one
 * flip at random; here 'all' means all.
 */
export function signFlips(nSubjects: number, nPermutations: number | 'all', tail: Tail, seed = 0): Int8Array[] {
  const maxPerms = 2 ** (nSubjects - (tail === 0 ? 1 : 0)) - 1;
  const out: Int8Array[] = [];
  if (nPermutations === 'all' || maxPerms < nPermutations) {
    for (let k = 1; k <= maxPerms; k++) {
      const s = new Int8Array(nSubjects);
      for (let b = 0; b < nSubjects; b++) s[b] = (Math.floor(k / 2 ** (nSubjects - 1 - b)) % 2) * 2 - 1;
      out.push(s);
    }
    return out;
  }
  const rand = makeRng(seed);
  const seen = new Set<string>();
  // For a two-sided test a flip and its mirror image give the same |statistic|: keep the last
  // participant positive so that the drawn flips are distinct up to that symmetry.
  const use = nSubjects - (tail === 0 ? 1 : 0);
  const want = Math.max(0, Math.floor(nPermutations) - 1);
  while (out.length < want) {
    const s = new Int8Array(nSubjects).fill(1);
    let key = '';
    for (let b = 0; b < use; b++) {
      s[b] = rand() < 0.5 ? -1 : 1;
      key += s[b] > 0 ? '1' : '0';
    }
    if (key.indexOf('0') < 0 || seen.has(key)) continue; // never the observed data, never twice
    seen.add(key);
    out.push(s);
  }
  return out;
}

export interface TfceTestResult {
  /** Signed TFCE scores (MNE's t_obs when threshold is a dict). */
  tfce: Float64Array;
  /** One-sample t of the observed data. */
  t: Float64Array;
  /** Pointwise FWER-corrected p-values. */
  p: Float64Array;
  /** Null distribution of the maximum score, observed first. */
  H0: Float64Array;
}

export interface PermOptions {
  nPermutations?: number | 'all';
  seed?: number;
  /** Called between chunks of permutations (for progress bars); return false to stop. */
  onProgress?: (done: number, total: number) => void;
}

/** One-sample TFCE permutation test (participants × tests), as MNE's with threshold=dict(...). */
export function tfceTest(X: ArrayLike<number>[], g: Graph | number[][], opts: TfceOptions & PermOptions = {}): TfceTestResult {
  const G = asGraph(g);
  const tail: Tail = opts.tail ?? 0;
  const W = new Workspace(G.n);
  const t = ttest1samp(X);
  const scores = tfceScores(t, G, opts, W);
  const flips = signFlips(X.length, opts.nPermutations ?? 1024, tail, opts.seed ?? 0);
  const H0 = new Float64Array(flips.length + 1);
  let mx = 0;
  for (const v of scores) if (v > mx) mx = v;
  H0[0] = mx;
  flips.forEach((s, k) => {
    const ts = ttest1samp(X, s);
    const sc = tfceScores(ts, G, opts, W);
    let m = 0;
    for (const v of sc) if (v > m) m = v;
    H0[k + 1] = m;
  });
  const p = pFromNull(scores, H0, 1);
  const tfce = new Float64Array(G.n);
  for (let i = 0; i < G.n; i++) tfce[i] = scores[i] * Math.sign(t[i]);
  return { tfce, t, p, H0 };
}

/** p = fraction of H0 at least as extreme (tail 1: ≥; tail −1: ≤; tail 0: |H0| ≥ |v|). */
export function pFromNull(values: ArrayLike<number>, H0: ArrayLike<number>, tail: Tail): Float64Array {
  const sorted = Float64Array.from(H0, (v) => (tail === 0 ? Math.abs(v) : tail === 1 ? v : -v)).sort();
  const n = sorted.length;
  const p = new Float64Array(values.length);
  for (let i = 0; i < values.length; i++) {
    const v = tail === 0 ? Math.abs(values[i]) : tail === 1 ? values[i] : -values[i];
    // count of sorted >= v
    let lo = 0;
    let hi = n;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (sorted[mid] < v) lo = mid + 1;
      else hi = mid;
    }
    p[i] = (n - lo) / n;
  }
  return p;
}

export interface ClusterTestResult {
  t: Float64Array;
  clusters: Cluster[];
  /** One p-value per cluster. */
  p: Float64Array;
  H0: Float64Array;
}

/** One-sample cluster-mass permutation test, as MNE's with a numeric threshold. */
export function clusterTest(X: ArrayLike<number>[], g: Graph | number[][], threshold: number, opts: { tail?: Tail } & PermOptions = {}): ClusterTestResult {
  const G = asGraph(g);
  const tail: Tail = opts.tail ?? 0;
  const W = new Workspace(G.n);
  const t = ttest1samp(X);
  const clusters = findClusters(t, G, threshold, tail);
  const flips = signFlips(X.length, opts.nPermutations ?? 1024, tail, opts.seed ?? 0);
  const H0 = new Float64Array(flips.length + 1);
  const masses = clusters.map((c) => c.mass);
  let orig = 0;
  if (masses.length) orig = tail === 0 ? Math.max(...masses.map(Math.abs)) : tail === 1 ? Math.max(...masses) : Math.min(...masses);
  H0[0] = orig;
  flips.forEach((s, k) => {
    H0[k + 1] = maxClusterMass(ttest1samp(X, s), G, threshold, tail, W);
  });
  return { t, clusters, p: pFromNull(masses, H0, tail), H0 };
}

/** Time a permutation loop can take, for chunking in demos: run fn over items in batches. */
export async function inBatches<T>(items: T[], batch: number, fn: (item: T, i: number) => void, onProgress?: (done: number) => boolean | void): Promise<boolean> {
  for (let i = 0; i < items.length; i += batch) {
    const end = Math.min(items.length, i + batch);
    for (let k = i; k < end; k++) fn(items[k], k);
    if (onProgress && onProgress(end) === false) return false;
    await new Promise((r) => setTimeout(r, 0));
  }
  return true;
}

export { Workspace };
