/**
 * EEG microstate analysis: global field power, GFP peaks, polarity-invariant
 * modified k-means, back-fitting with temporal smoothing, and the usual
 * temporal parameters.
 *
 * Every function mirrors pycrostates 0.7.0 (ModKMeans._compute_maps,
 * _BaseCluster._segment / _smooth_segment / _reject_edge_segments,
 * Segmentation.compute_parameters, compute_transition_matrix) so that, given
 * the same initial samples, the browser and Python give the same maps and
 * labels (see src/lib/dsp/__tests__/microstates.test.ts).
 *
 * Conventions: continuous data are channels x time (Float64Array per channel);
 * a set of topographies (GFP-peak samples, maps) is a flat row-major
 * Float64Array of n rows x nCh columns.
 */
import { rng } from './random';

/** Global field power: the spatial standard deviation (ddof 0) at each sample. */
export function gfp(data: Float64Array[]): Float64Array {
  const nCh = data.length;
  const nT = data[0].length;
  const out = new Float64Array(nT);
  for (let t = 0; t < nT; t++) {
    let m = 0;
    for (let c = 0; c < nCh; c++) m += data[c][t];
    m /= nCh;
    let v = 0;
    for (let c = 0; c < nCh; c++) v += (data[c][t] - m) ** 2;
    out[t] = Math.sqrt(v / nCh);
  }
  return out;
}

/** Mask (1 = good) from bad intervals given as [start, stop) sample pairs. */
export function goodMask(nT: number, bad: [number, number][]): Uint8Array {
  const m = new Uint8Array(nT).fill(1);
  for (const [a, b] of bad) for (let t = Math.max(0, a); t < Math.min(nT, b); t++) m[t] = 0;
  return m;
}

/** Contiguous good stretches of a mask as [start, end) pairs. */
export function goodSegments(mask: Uint8Array): [number, number][] {
  const out: [number, number][] = [];
  let s = -1;
  for (let t = 0; t <= mask.length; t++) {
    const g = t < mask.length && mask[t] === 1;
    if (g && s < 0) s = t;
    if (!g && s >= 0) {
      out.push([s, t]);
      s = -1;
    }
  }
  return out;
}

/**
 * Local maxima with a minimum distance between peaks, with the semantics of
 * scipy.signal.find_peaks(x, distance=d): flat plateaus give their middle
 * sample; peaks closer than d are removed, keeping the higher one.
 */
export function findPeaks(x: ArrayLike<number>, distance = 1): number[] {
  const n = x.length;
  const peaks: number[] = [];
  let i = 1;
  const iMax = n - 1;
  while (i < iMax) {
    if (x[i - 1] < x[i]) {
      let ahead = i + 1;
      while (ahead < iMax && x[ahead] === x[i]) ahead++;
      if (x[ahead] < x[i]) {
        peaks.push((i + ahead - 1) >> 1);
        i = ahead;
      }
    }
    i++;
  }
  if (distance <= 1 || peaks.length < 2) return peaks;
  const keep = new Uint8Array(peaks.length).fill(1);
  const order = peaks.map((_, j) => j).sort((a, b) => x[peaks[a]] - x[peaks[b]] || a - b);
  for (let r = order.length - 1; r >= 0; r--) {
    const j = order[r];
    if (!keep[j]) continue;
    for (let k = j - 1; k >= 0 && peaks[j] - peaks[k] < distance; k--) keep[k] = 0;
    for (let k = j + 1; k < peaks.length && peaks[k] - peaks[j] < distance; k++) keep[k] = 0;
  }
  return peaks.filter((_, j) => keep[j]);
}

export interface PeakSet {
  /** Sample index (in the original recording) of each peak. */
  idx: number[];
  /** nPeaks x nCh topographies, row-major. */
  X: Float64Array;
  nCh: number;
}

/**
 * GFP peaks of the good samples. As in pycrostates.extract_gfp_peaks with
 * reject_by_annotation, the good stretches are concatenated first and the
 * peaks are found on the concatenated GFP.
 */
export function gfpPeaks(data: Float64Array[], mask?: Uint8Array, distance = 2): PeakSet {
  const nCh = data.length;
  const nT = data[0].length;
  const keepT: number[] = [];
  for (let t = 0; t < nT; t++) if (!mask || mask[t]) keepT.push(t);
  const g = gfp(data.map((ch) => Float64Array.from(keepT, (t) => ch[t])));
  const pk = findPeaks(g, distance);
  const X = new Float64Array(pk.length * nCh);
  pk.forEach((p, r) => {
    for (let c = 0; c < nCh; c++) X[r * nCh + c] = data[c][keepT[p]];
  });
  return { idx: pk.map((p) => keepT[p]), X, nCh };
}

function rowDot(A: Float64Array, i: number, B: Float64Array, j: number, nCh: number): number {
  let s = 0;
  const a = i * nCh;
  const b = j * nCh;
  for (let c = 0; c < nCh; c++) s += A[a + c] * B[b + c];
  return s;
}

/** Index of the map with the largest absolute projection, for each row of X. */
export function assignRows(X: Float64Array, maps: Float64Array, nCh: number): Int32Array {
  const n = X.length / nCh;
  const k = maps.length / nCh;
  const seg = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let best = -1;
    let bi = 0;
    for (let s = 0; s < k; s++) {
      const a = Math.abs(rowDot(maps, s, X, i, nCh));
      if (a > best) {
        best = a;
        bi = s;
      }
    }
    seg[i] = bi;
  }
  return seg;
}

/** Pearson correlation of two vectors (pycrostates _corr_vectors for one pair). */
export function corr(a: ArrayLike<number>, b: ArrayLike<number>, ao = 0, bo = 0, n = a.length): number {
  let ma = 0;
  let mb = 0;
  for (let c = 0; c < n; c++) {
    ma += a[ao + c];
    mb += b[bo + c];
  }
  ma /= n;
  mb /= n;
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (let c = 0; c < n; c++) {
    const x = a[ao + c] - ma;
    const y = b[bo + c] - mb;
    sab += x * y;
    saa += x * x;
    sbb += y * y;
  }
  return sab / Math.sqrt(saa * sbb);
}

/**
 * Global explained variance of a set of topographies by maps:
 * sum((GFP_t * corr(x_t, map_l(t)))^2) / sum(GFP_t^2), with l(t) the map of
 * largest absolute projection (pycrostates _compute_gev).
 */
export function gevOf(X: Float64Array, maps: Float64Array, nCh: number, seg?: Int32Array): number {
  const n = X.length / nCh;
  const labels = seg ?? assignRows(X, maps, nCh);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    let m = 0;
    for (let c = 0; c < nCh; c++) m += X[i * nCh + c];
    m /= nCh;
    let v = 0;
    for (let c = 0; c < nCh; c++) v += (X[i * nCh + c] - m) ** 2;
    const g2 = v / nCh;
    const r = corr(maps, X, labels[i] * nCh, i * nCh, nCh);
    num += g2 * r * r;
    den += g2;
  }
  return num / den;
}

export interface KMeansRun {
  maps: Float64Array;
  converged: boolean;
  nIter: number;
  gev: number;
}

/**
 * One modified k-means run from given initial rows (pycrostates
 * ModKMeans._compute_maps followed by _compute_gev). initIdx index the rows
 * of X after rows of zero norm are dropped (there are none in real EEG).
 */
export function modKMeansRun(
  Xin: Float64Array,
  nCh: number,
  initIdx: number[],
  maxIter = 300,
  tol = 1e-6,
): KMeansRun {
  // drop zero-norm rows
  const nIn = Xin.length / nCh;
  const rows: number[] = [];
  for (let i = 0; i < nIn; i++) if (rowDot(Xin, i, Xin, i, nCh) !== 0) rows.push(i);
  const X = rows.length === nIn ? Xin : new Float64Array(rows.length * nCh);
  if (X !== Xin) rows.forEach((r, i) => X.set(Xin.subarray(r * nCh, (r + 1) * nCh), i * nCh));
  const n = rows.length;
  const k = initIdx.length;
  let sumSq = 0;
  for (let j = 0; j < X.length; j++) sumSq += X[j] * X[j];

  const maps = new Float64Array(k * nCh);
  initIdx.forEach((r, s) => {
    const nrm = Math.sqrt(rowDot(X, r, X, r, nCh));
    for (let c = 0; c < nCh; c++) maps[s * nCh + c] = X[r * nCh + c] / nrm;
  });

  const act = new Float64Array(k * n);
  const seg = new Int32Array(n);
  let prev = Infinity;
  let converged = false;
  let it = 0;
  for (; it < maxIter; it++) {
    for (let s = 0; s < k; s++) for (let i = 0; i < n; i++) act[s * n + i] = rowDot(maps, s, X, i, nCh);
    for (let i = 0; i < n; i++) {
      let best = -1;
      for (let s = 0; s < k; s++) {
        const a = Math.abs(act[s * n + i]);
        if (a > best) {
          best = a;
          seg[i] = s;
        }
      }
    }
    for (let s = 0; s < k; s++) {
      const m = new Float64Array(nCh);
      let any = false;
      for (let i = 0; i < n; i++) {
        if (seg[i] !== s) continue;
        any = true;
        const w = act[s * n + i];
        for (let c = 0; c < nCh; c++) m[c] += X[i * nCh + c] * w;
      }
      let nrm = 0;
      for (let c = 0; c < nCh; c++) nrm += m[c] * m[c];
      nrm = Math.sqrt(nrm);
      for (let c = 0; c < nCh; c++) maps[s * nCh + c] = any ? m[c] / nrm : 0;
    }
    let actSq = 0;
    for (let i = 0; i < n; i++) actSq += rowDot(maps, seg[i], X, i, nCh) ** 2;
    const residual = Math.abs(sumSq - actSq) / (n * (nCh - 1));
    if (prev - residual < tol * residual) {
      converged = true;
      it++;
      break;
    }
    prev = residual;
  }
  return { maps, converged, nIter: it, gev: gevOf(X, maps, nCh) };
}

/** k distinct integers from [0, n), drawn with a seeded generator (partial Fisher-Yates). */
export function chooseDistinct(rand: () => number, n: number, k: number): number[] {
  const pool = Array.from({ length: n }, (_, i) => i);
  for (let i = 0; i < k; i++) {
    const j = i + Math.floor(rand() * (n - i));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  return pool.slice(0, k);
}

export interface KMeansOptions {
  nInit?: number;
  maxIter?: number;
  tol?: number;
  seed?: number;
}

/** Best of nInit modified k-means runs (highest GEV), each from k random GFP peaks. */
export function modKMeans(X: Float64Array, nCh: number, k: number, opts: KMeansOptions = {}): KMeansRun {
  const { nInit = 20, maxIter = 300, tol = 1e-6, seed = 42 } = opts;
  const rand = rng(seed);
  const n = X.length / nCh;
  let best: KMeansRun | null = null;
  for (let r = 0; r < nInit; r++) {
    const run = modKMeansRun(X, nCh, chooseDistinct(rand, n, k), maxIter, tol);
    if (!best || run.gev > best.gev) best = run;
  }
  return best as KMeansRun;
}

/** Correlation matrix (rows of A vs rows of B), e.g. to match maps across fits. */
export function mapCorrelations(A: Float64Array, B: Float64Array, nCh: number): number[][] {
  const na = A.length / nCh;
  const nb = B.length / nCh;
  return Array.from({ length: na }, (_, i) => Array.from({ length: nb }, (_, j) => corr(A, B, i * nCh, j * nCh, nCh)));
}

export interface SegmentOptions {
  /** Smoothing strength (pycrostates factor); 0 = no smoothing. */
  factor?: number;
  /** Half-width of the smoothing window in samples. */
  halfWindow?: number;
  tol?: number;
  maxIter?: number;
  /** Set the first and last segment of every good stretch to -1. */
  rejectEdges?: boolean;
  /** 1 = good sample; bad samples are labelled -1. */
  mask?: Uint8Array;
}

/** Labels of one good stretch: data channels x time (already a copy). */
function segmentStretch(
  data: Float64Array[],
  states: Float64Array,
  nCh: number,
  factor: number,
  tol: number,
  h: number,
  maxIter: number,
): Int32Array {
  const nT = data[0].length;
  const k = states.length / nCh;
  // per-sample average reference
  for (let t = 0; t < nT; t++) {
    let m = 0;
    for (let c = 0; c < nCh; c++) m += data[c][t];
    m /= nCh;
    for (let c = 0; c < nCh; c++) data[c][t] -= m;
  }
  // A[u][t] = states_u . data_t ; Vvar[t] = |data_t|^2
  const A = Array.from({ length: k }, () => new Float64Array(nT));
  const Vvar = new Float64Array(nT);
  for (let t = 0; t < nT; t++) {
    for (let c = 0; c < nCh; c++) Vvar[t] += data[c][t] ** 2;
    for (let u = 0; u < k; u++) {
      let s = 0;
      for (let c = 0; c < nCh; c++) s += states[u * nCh + c] * data[c][t];
      A[u][t] = s;
    }
  }
  let labels: Int32Array = new Int32Array(nT);
  for (let t = 0; t < nT; t++) {
    let best = -1;
    for (let u = 0; u < k; u++) {
      const a = Math.abs(A[u][t]);
      if (a > best) {
        best = a;
        labels[t] = u;
      }
    }
  }
  if (factor === 0 || nT < 2 * h + 1) return labels;

  const resid = (lab: Int32Array) => {
    let s = 0;
    for (let t = 0; t < nT; t++) s += Vvar[t] - A[lab[t]][t] ** 2;
    return s / (nT * (nCh - 1));
  };
  const e = resid(labels);
  let S0 = 0;
  let prevLabels: Int32Array | null = null as Int32Array | null;
  const Nb = Array.from({ length: k }, () => new Float64Array(nT));
  for (let it = 0; it < maxIter; it++) {
    // neighbour counts in a window that includes the current sample, truncated at the edges
    for (let u = 0; u < k; u++) Nb[u].fill(0);
    for (let t = 0; t < nT; t++) {
      const u = labels[t];
      const lo = Math.max(0, t - h);
      const hi = Math.min(nT - 1, t + h);
      for (let s = lo; s <= hi; s++) Nb[u][s] += 1;
    }
    const dlt = new Int32Array(nT);
    for (let t = 0; t < nT; t++) {
      let best = Infinity;
      for (let u = 0; u < k; u++) {
        const x = (Vvar[t] - A[u][t] ** 2) / (2 * e * (nCh - 1)) - factor * Nb[u][t];
        if (x < best) {
          best = x;
          dlt[t] = u;
        }
      }
    }
    if (prevLabels && dlt.every((v, t) => v === (prevLabels as Int32Array)[t])) {
      if (resid(prevLabels) < S0) labels = prevLabels;
      break;
    }
    prevLabels = labels;
    labels = dlt;
    const Su = resid(labels);
    if (Math.abs(Su - S0) <= Math.abs(tol * Su)) break;
    S0 = Su;
  }
  return labels;
}

function rejectEdgeSegments(seg: Int32Array): void {
  const n = seg.length;
  let a = 0;
  while (a < n && seg[a] === seg[0]) a++;
  if (a === n) a = 0; // all one label: numpy argmax of all-False is 0
  for (let t = 0; t < a; t++) seg[t] = -1;
  let b = 0;
  while (b < n && seg[n - 1 - b] === seg[n - 1]) b++;
  if (b === n) b = 0;
  // numpy seg[-0:] is the whole array
  for (let t = b === 0 ? 0 : n - b; t < n; t++) seg[t] = -1;
}

/**
 * Back-fit maps to every sample (pycrostates ModKMeans.predict with
 * reject_by_annotation): each good stretch is segmented on its own; with
 * smoothing, stretches shorter than 2*halfWindow+1 samples stay unlabelled.
 * Returns labels (-1 = unlabelled).
 */
export function backfit(data: Float64Array[], maps: Float64Array, opts: SegmentOptions = {}): Int32Array {
  const { factor = 0, halfWindow = 3, tol = 10e-6, maxIter = 1000, rejectEdges = true } = opts;
  const nCh = data.length;
  const nT = data[0].length;
  const k = maps.length / nCh;
  const states = new Float64Array(maps);
  for (let u = 0; u < k; u++) {
    let m = 0;
    for (let c = 0; c < nCh; c++) m += states[u * nCh + c];
    m /= nCh;
    let nrm = 0;
    for (let c = 0; c < nCh; c++) {
      states[u * nCh + c] -= m;
      nrm += states[u * nCh + c] ** 2;
    }
    nrm = Math.sqrt(nrm);
    for (let c = 0; c < nCh; c++) states[u * nCh + c] /= nrm;
  }
  const out = new Int32Array(nT).fill(-1);
  const stretches = opts.mask ? goodSegments(opts.mask) : [[0, nT] as [number, number]];
  for (const [a, b] of stretches) {
    if (factor !== 0 && b - a < 2 * halfWindow + 1) continue;
    const seg = segmentStretch(
      data.map((ch) => ch.slice(a, b)),
      states,
      nCh,
      factor,
      tol,
      halfWindow,
      maxIter,
    );
    if (rejectEdges) rejectEdgeSegments(seg);
    out.set(seg, a);
  }
  return out;
}

export interface ClassParams {
  /** Mean duration of a segment (s). */
  meandurs: number;
  /** Segments per second of labelled data. */
  occurrences: number;
  /** Fraction of labelled samples. */
  timecov: number;
  /** Mean absolute spatial correlation between map and data. */
  meanCorr: number;
  /** Contribution to GEV with GFP normalized over labelled samples (pycrostates norm_gfp). */
  gev: number;
}

/** Temporal parameters per class (pycrostates Segmentation.compute_parameters, norm_gfp=True). */
export function segmentationParams(
  labels: Int32Array,
  data: Float64Array[],
  maps: Float64Array,
  sfreq: number,
): ClassParams[] {
  const nCh = data.length;
  const k = maps.length / nCh;
  const nT = labels.length;
  const g = gfp(data);
  let nl = 0;
  let norm = 0;
  for (let t = 0; t < nT; t++) {
    if (labels[t] !== -1) {
      nl++;
      norm += g[t] * g[t];
    }
  }
  norm = Math.sqrt(norm);
  let gsum = 0;
  for (let t = 0; t < nT; t++) gsum += (g[t] / norm) ** 2;
  // runs
  const runs: { s: number; len: number }[] = [];
  for (let t = 0; t < nT; ) {
    let e = t;
    while (e < nT && labels[e] === labels[t]) e++;
    runs.push({ s: labels[t], len: e - t });
    t = e;
  }
  const col = new Float64Array(nCh);
  return Array.from({ length: k }, (_, s) => {
    const lens = runs.filter((r) => r.s === s).map((r) => r.len);
    if (lens.length === 0) return { meandurs: 0, occurrences: 0, timecov: 0, meanCorr: 0, gev: 0 };
    let sc = 0;
    let gev = 0;
    let n = 0;
    for (let t = 0; t < nT; t++) {
      if (labels[t] !== s) continue;
      for (let c = 0; c < nCh; c++) col[c] = data[c][t];
      const r = corr(maps, col, s * nCh, 0, nCh);
      sc += Math.abs(r);
      gev += ((g[t] / norm) * r) ** 2;
      n++;
    }
    const tot = lens.reduce((a, b) => a + b, 0);
    return {
      meandurs: tot / lens.length / sfreq,
      occurrences: (lens.length / nl) * sfreq,
      timecov: tot / nl,
      meanCorr: sc / n,
      gev: gev / gsum,
    };
  });
}

/**
 * GEV of a back-fitted segmentation over the labelled samples only:
 * sum over labelled t of (GFP_t * corr(x_t, map))^2 / sum of GFP_t^2.
 */
export function labelledGev(labels: Int32Array, data: Float64Array[], maps: Float64Array): number {
  const nCh = data.length;
  const g = gfp(data);
  const col = new Float64Array(nCh);
  let num = 0;
  let den = 0;
  for (let t = 0; t < labels.length; t++) {
    if (labels[t] === -1) continue;
    for (let c = 0; c < nCh; c++) col[c] = data[c][t];
    const r = corr(maps, col, labels[t] * nCh, 0, nCh);
    num += (g[t] * r) ** 2;
    den += g[t] ** 2;
  }
  return num / den;
}

/**
 * Transition probabilities between classes (pycrostates
 * compute_transition_matrix, stat='probability', ignore_repetitions=True):
 * runs are collapsed, transitions into or out of -1 are skipped, rows sum to 1.
 */
export function transitionMatrix(labels: Int32Array, k: number): number[][] {
  const T = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  const collapsed: number[] = [];
  for (let t = 0; t < labels.length; t++) if (t === 0 || labels[t] !== labels[t - 1]) collapsed.push(labels[t]);
  for (let i = 0; i + 1 < collapsed.length; i++) {
    const a = collapsed[i];
    const b = collapsed[i + 1];
    if (a === -1 || b === -1) continue;
    T[a][b] += 1;
  }
  return T.map((row) => {
    const s = row.reduce((x, y) => x + y, 0);
    return row.map((v) => (s > 0 ? v / s : 0));
  });
}
