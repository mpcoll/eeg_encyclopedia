/**
 * Source-space analysis helpers for the ROI, connectivity and group-statistics pages:
 * label time courses as MNE-Python extracts them, connectivity measures on analytic (complex)
 * signals, and a spatial cluster permutation test on the ico-3 source mesh.
 *
 * Checked against MNE-Python 1.13 (label_sign_flip, extract_label_time_course,
 * spatial_src_adjacency, permutation_cluster_1samp_test) in
 * src/lib/dsp/__tests__/sourceAnalysis.test.ts; fixtures from
 * data/scripts/make_source_analysis_fixtures.py.
 */
import { eigSym } from './linalg';
import { rng } from './random';
import { pTwoSided } from './stats';
import { vertexNeighbors, type SourceMesh } from '../data/sourceModel';

// --- ROI time courses -----------------------------------------------------------------------

export type RoiMode = 'mean' | 'mean_flip' | 'pca_flip' | 'max';

/**
 * MNE's label_sign_flip: +1/−1 per vertex of a label, the sign of the vertex normal projected on
 * the dominant normal direction of the label (first right singular vector of the normals,
 * oriented so that the mean projection is positive).
 */
export function labelSignFlip(normals: ArrayLike<number>, verts: ArrayLike<number>): Float64Array {
  const n = verts.length;
  const out = new Float64Array(n);
  if (n === 0) return out;
  // Nᵀ N (3 × 3); its top eigenvector is the first right singular vector of N.
  const M = new Float64Array(9);
  for (let k = 0; k < n; k++) {
    const v = verts[k];
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) M[3 * a + b] += normals[3 * v + a] * normals[3 * v + b];
  }
  const { vectors } = eigSym(M, 3);
  const d = [vectors[0], vectors[3], vectors[6]];
  let mean = 0;
  const dots = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const v = verts[k];
    dots[k] = normals[3 * v] * d[0] + normals[3 * v + 1] * d[1] + normals[3 * v + 2] * d[2];
    mean += dots[k];
  }
  const s = mean < 0 ? -1 : 1;
  for (let k = 0; k < n; k++) out[k] = Math.sign(s * dots[k]);
  return out;
}

/** Top singular triplet of D (rows × cols, given as rows) by power iteration on Dᵀ D. */
function topSingular(rows: ArrayLike<number>[], maxIter = 1000, tol = 1e-13): { u: Float64Array; s: number; v: Float64Array } {
  const m = rows.length;
  const n = rows[0].length;
  let v = new Float64Array(n);
  // Start from the column sums of |D| (positive, so never orthogonal to the top vector in practice).
  for (const r of rows) for (let j = 0; j < n; j++) v[j] += Math.abs(r[j]) + 1e-9 * (j + 1);
  let norm = Math.hypot(...v);
  for (let j = 0; j < n; j++) v[j] /= norm;
  const u = new Float64Array(m);
  let prev = 0;
  for (let it = 0; it < maxIter; it++) {
    for (let i = 0; i < m; i++) {
      let s = 0;
      const r = rows[i];
      for (let j = 0; j < n; j++) s += r[j] * v[j];
      u[i] = s;
    }
    const w = new Float64Array(n);
    for (let i = 0; i < m; i++) {
      const r = rows[i];
      const ui = u[i];
      for (let j = 0; j < n; j++) w[j] += r[j] * ui;
    }
    norm = 0;
    for (let j = 0; j < n; j++) norm += w[j] * w[j];
    norm = Math.sqrt(norm);
    if (norm === 0) break;
    for (let j = 0; j < n; j++) w[j] /= norm;
    v = w;
    if (Math.abs(norm - prev) <= tol * norm) break;
    prev = norm;
  }
  // u = D v / s
  let s2 = 0;
  for (let i = 0; i < m; i++) {
    let s = 0;
    const r = rows[i];
    for (let j = 0; j < n; j++) s += r[j] * v[j];
    u[i] = s;
    s2 += s * s;
  }
  const s = Math.sqrt(s2);
  if (s > 0) for (let i = 0; i < m; i++) u[i] /= s;
  return { u, s, v };
}

/**
 * One ROI time course from the time courses of the label's vertices (rows[k][t]), as MNE's
 * extract_label_time_course: 'mean', 'mean_flip' (mean after the sign flip), 'pca_flip' (first
 * principal component, signed with the flip and scaled to the RMS of the label) or 'max'
 * (largest absolute value across vertices).
 */
export function extractRoi(rows: ArrayLike<number>[], flip: ArrayLike<number>, mode: RoiMode): Float64Array {
  const m = rows.length;
  const n = rows[0].length;
  const out = new Float64Array(n);
  if (mode === 'pca_flip') {
    const { u, v } = topSingular(rows);
    let dot = 0;
    let fro = 0;
    for (let i = 0; i < m; i++) {
      dot += u[i] * flip[i];
      const r = rows[i];
      for (let j = 0; j < n; j++) fro += r[j] * r[j];
    }
    const scale = (Math.sign(dot) * Math.sqrt(fro)) / Math.sqrt(m);
    for (let j = 0; j < n; j++) out[j] = scale * v[j];
    return out;
  }
  for (let i = 0; i < m; i++) {
    const r = rows[i];
    const f = mode === 'mean_flip' ? flip[i] : 1;
    for (let j = 0; j < n; j++) {
      if (mode === 'max') out[j] = Math.max(out[j], Math.abs(r[j]));
      else out[j] += (f * r[j]) / m;
    }
  }
  return out;
}

/** Vertex lists of every Desikan–Killiany label in each hemisphere: index 2·label + hemi. */
export function allLabels(mesh: SourceMesh): { name: string; hemi: 0 | 1; verts: number[] }[] {
  const out = mesh.labelNames.flatMap((name) => [0, 1].map((h) => ({ name, hemi: h as 0 | 1, verts: [] as number[] })));
  for (let v = 0; v < mesh.nVertices; v++) {
    const l = mesh.label[v];
    if (l >= 0) out[2 * l + mesh.hemi[v]].verts.push(v);
  }
  return out;
}

// --- Connectivity on analytic signals ----------------------------------------------------------

/** A complex time series (or vector) as separate real and imaginary parts. */
export interface Complex {
  re: Float64Array;
  im: Float64Array;
}

/** Coherency of two analytic signals: Σ x ȳ / √(Σ|x|² Σ|y|²) (complex). */
export function coherency(x: Complex, y: Complex): { re: number; im: number } {
  let sr = 0;
  let si = 0;
  let px = 0;
  let py = 0;
  for (let t = 0; t < x.re.length; t++) {
    sr += x.re[t] * y.re[t] + x.im[t] * y.im[t];
    si += x.im[t] * y.re[t] - x.re[t] * y.im[t];
    px += x.re[t] ** 2 + x.im[t] ** 2;
    py += y.re[t] ** 2 + y.im[t] ** 2;
  }
  const d = Math.sqrt(px * py) || 1;
  return { re: sr / d, im: si / d };
}

/** Weighted phase-lag index (Vinck et al., 2011): |Σ Im(x ȳ)| / Σ |Im(x ȳ)|. */
export function wpli(x: Complex, y: Complex): number {
  let num = 0;
  let den = 0;
  for (let t = 0; t < x.re.length; t++) {
    const im = x.im[t] * y.re[t] - x.re[t] * y.im[t];
    num += im;
    den += Math.abs(im);
  }
  return den > 0 ? Math.abs(num) / den : 0;
}

function pearson(a: Float64Array, b: Float64Array): number {
  const n = a.length;
  let ma = 0;
  let mb = 0;
  for (let i = 0; i < n; i++) {
    ma += a[i];
    mb += b[i];
  }
  ma /= n;
  mb /= n;
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - ma;
    const db = b[i] - mb;
    sab += da * db;
    saa += da * da;
    sbb += db * db;
  }
  return saa > 0 && sbb > 0 ? sab / Math.sqrt(saa * sbb) : 0;
}

const EPS = 1e-30;

/**
 * Amplitude-envelope correlation. Plain: corr(f|x|, f|y|). Orthogonalized (Hipp et al., 2012):
 * the part of y with the same phase as x is removed, y⊥x = Im(y x̄ / |x|), and the envelope of x
 * is correlated with |y⊥x|; the two directions are averaged. f = log(·²) (log power, as Hipp et
 * al.) or the identity (amplitude, mne-connectivity's default).
 */
export function envelopeCorrelation(x: Complex, y: Complex, opts: { orthogonalize?: boolean; log?: boolean } = {}): number {
  const n = x.re.length;
  const f = opts.log ? (a: number) => Math.log(a * a + EPS) : (a: number) => a;
  const ax = new Float64Array(n);
  const ay = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    ax[t] = Math.hypot(x.re[t], x.im[t]);
    ay[t] = Math.hypot(y.re[t], y.im[t]);
  }
  if (!opts.orthogonalize) return pearson(ax.map(f), ay.map(f));
  const yx = new Float64Array(n);
  const xy = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    const imXbarY = x.re[t] * y.im[t] - x.im[t] * y.re[t]; // Im(y x̄)
    yx[t] = f(Math.abs(imXbarY) / (ax[t] || EPS));
    xy[t] = f(Math.abs(imXbarY) / (ay[t] || EPS)); // |Im(x ȳ)| / |y|
  }
  return 0.5 * (pearson(ax.map(f), yx) + pearson(ay.map(f), xy));
}

/**
 * Seed coherency with every source from a sensor cross-spectral matrix S (nChan × nChan,
 * Hermitian, row-major re/im) and a linear inverse K (nSrc × nChan): C_sv = K_s S K_vᵀ / √(P_s P_v).
 * `power` (diag K S Kᵀ) can be passed in to avoid recomputing it for every seed.
 */
export function sourcePower(K: ArrayLike<number>, nSrc: number, nChan: number, S: Complex): Float64Array {
  const out = new Float64Array(nSrc);
  const tmp = new Float64Array(nChan);
  for (let v = 0; v < nSrc; v++) {
    const o = v * nChan;
    for (let c = 0; c < nChan; c++) {
      let s = 0;
      for (let d = 0; d < nChan; d++) s += S.re[c * nChan + d] * K[o + d];
      tmp[c] = s;
    }
    let p = 0;
    for (let c = 0; c < nChan; c++) p += K[o + c] * tmp[c];
    out[v] = p;
  }
  return out;
}

export function seedCoherency(K: ArrayLike<number>, nSrc: number, nChan: number, S: Complex, seed: number, power: Float64Array): Complex {
  const ks = new Float64Array(nChan);
  for (let c = 0; c < nChan; c++) ks[c] = K[seed * nChan + c];
  // a = K_s S (row vector, complex)
  const ar = new Float64Array(nChan);
  const ai = new Float64Array(nChan);
  for (let d = 0; d < nChan; d++) {
    let r = 0;
    let i = 0;
    for (let c = 0; c < nChan; c++) {
      r += ks[c] * S.re[c * nChan + d];
      i += ks[c] * S.im[c * nChan + d];
    }
    ar[d] = r;
    ai[d] = i;
  }
  const re = new Float64Array(nSrc);
  const im = new Float64Array(nSrc);
  const ps = power[seed];
  for (let v = 0; v < nSrc; v++) {
    let r = 0;
    let i = 0;
    const o = v * nChan;
    for (let d = 0; d < nChan; d++) {
      r += ar[d] * K[o + d];
      i += ai[d] * K[o + d];
    }
    const den = Math.sqrt(ps * power[v]) || 1;
    re[v] = r / den;
    im[v] = i / den;
  }
  return { re, im };
}

// --- Group statistics -----------------------------------------------------------------------

/**
 * Adjacency of the 1284 ico-3 sources (indices 0..1283 into mesh.ico3), the edges of the ico-3
 * triangulation, as mne.spatial_src_adjacency gives it. Every ico-4 vertex that is not an ico-3
 * source is the midpoint of an ico-3 edge, and its two ico-3 neighbours are that edge's ends.
 */
export function ico3Adjacency(mesh: SourceMesh): number[][] {
  const k3 = new Int32Array(mesh.nVertices).fill(-1);
  mesh.ico3.forEach((v, k) => (k3[v] = k));
  const nb = vertexNeighbors(mesh);
  const adj: Set<number>[] = Array.from({ length: mesh.ico3.length }, () => new Set<number>());
  for (let v = 0; v < mesh.nVertices; v++) {
    if (k3[v] >= 0) continue;
    const p = nb[v].filter((u) => k3[u] >= 0).map((u) => k3[u]);
    if (p.length === 2) {
      adj[p[0]].add(p[1]);
      adj[p[1]].add(p[0]);
    }
  }
  return adj.map((s) => [...s].sort((a, b) => a - b));
}

/** One-sample t across subjects (X[subject][test]), as mne.stats.ttest_1samp_no_p (sigma = 0). */
export function ttest1samp(X: ArrayLike<number>[]): Float64Array {
  const n = X.length;
  const m = X[0].length;
  const t = new Float64Array(m);
  for (let j = 0; j < m; j++) {
    let s = 0;
    let ss = 0;
    for (let i = 0; i < n; i++) {
      s += X[i][j];
      ss += X[i][j] * X[i][j];
    }
    const mean = s / n;
    const v = (ss - n * mean * mean) / (n - 1);
    t[j] = v > 0 ? mean / Math.sqrt(v / n) : 0;
  }
  return t;
}

export interface Cluster {
  /** Test indices in the cluster (ascending). */
  idx: number[];
  /** Sum of the statistic over the cluster (MNE's cluster statistic). */
  stat: number;
}

/**
 * Connected supra-threshold clusters. tail 0: t > thr and t < −thr, clustered separately (as MNE);
 * tail 1: t > thr only; tail −1: t < −thr only.
 */
export function findClusters(t: ArrayLike<number>, thr: number, adj: number[][], tail: -1 | 0 | 1 = 0): Cluster[] {
  const out: Cluster[] = [];
  const signs = tail === 0 ? [1, -1] : [tail];
  for (const sg of signs) {
    const seen = new Uint8Array(t.length);
    for (let i = 0; i < t.length; i++) {
      if (seen[i] || sg * t[i] <= thr) continue;
      const idx: number[] = [];
      const stack = [i];
      seen[i] = 1;
      while (stack.length) {
        const k = stack.pop()!;
        idx.push(k);
        for (const nb of adj[k])
          if (!seen[nb] && sg * t[nb] > thr) {
            seen[nb] = 1;
            stack.push(nb);
          }
      }
      idx.sort((a, b) => a - b);
      let s = 0;
      for (const k of idx) s += t[k];
      out.push({ idx, stat: s });
    }
  }
  return out;
}

export interface ClusterTestResult {
  t: Float64Array;
  clusters: Cluster[];
  /** p-value of each cluster: share of the permutation distribution (original included) whose
   * largest |cluster statistic| is at least as large (two-sided), as MNE. */
  pvals: number[];
  /** Max cluster statistic of each permutation (first = observed). */
  H0: Float64Array;
}

/**
 * One-sample (paired-difference) spatial cluster permutation test, as
 * mne.stats.permutation_cluster_1samp_test(X, threshold, adjacency=adj, tail=tail): signs of whole
 * subjects are flipped at random; the null distribution is the largest cluster statistic of each
 * permutation (0 when there is none). The random sign flips differ from MNE's, so p-values agree
 * only up to Monte Carlo error; t and the clusters agree exactly.
 */
export function clusterTest1samp(X: ArrayLike<number>[], opts: { threshold: number; adjacency: number[][]; nPermutations?: number; tail?: -1 | 0 | 1; seed?: number }): ClusterTestResult {
  const { threshold, adjacency } = opts;
  const tail = opts.tail ?? 0;
  const nPerm = opts.nPermutations ?? 1000;
  const n = X.length;
  const m = X[0].length;
  const ss = new Float64Array(m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) ss[j] += X[i][j] * X[i][j];
  const tFrom = (signs: number[]) => {
    const t = new Float64Array(m);
    for (let i = 0; i < n; i++) {
      const s = signs[i];
      const x = X[i];
      for (let j = 0; j < m; j++) t[j] += s * x[j];
    }
    for (let j = 0; j < m; j++) {
      const mean = t[j] / n;
      const v = (ss[j] - n * mean * mean) / (n - 1);
      t[j] = v > 0 ? mean / Math.sqrt(v / n) : 0;
    }
    return t;
  };
  const maxStat = (cl: Cluster[]) => {
    let best = 0;
    for (const c of cl) {
      const v = tail === 0 ? Math.abs(c.stat) : tail * c.stat;
      if (v > best) best = v;
    }
    return best;
  };
  const t = tFrom(new Array(n).fill(1));
  const clusters = findClusters(t, threshold, adjacency, tail);
  const H0 = new Float64Array(nPerm);
  H0[0] = maxStat(clusters);
  const rand = rng(opts.seed ?? 0);
  for (let p = 1; p < nPerm; p++) {
    const signs = Array.from({ length: n }, () => (rand() < 0.5 ? -1 : 1));
    H0[p] = maxStat(findClusters(tFrom(signs), threshold, adjacency, tail));
  }
  const pvals = clusters.map((c) => {
    const v = tail === 0 ? Math.abs(c.stat) : tail * c.stat;
    let k = 0;
    for (let p = 0; p < nPerm; p++) if (H0[p] >= v - 1e-12 * Math.abs(v)) k++;
    return k / nPerm;
  });
  return { t, clusters, pvals, H0 };
}

/** Two-sided critical |t| for a given p (bisection on stats.pTwoSided). */
export function tQuantile(p: number, df: number): number {
  let lo = 0;
  let hi = 100;
  for (let i = 0; i < 100; i++) {
    const mid = 0.5 * (lo + hi);
    if (pTwoSided(mid, df) > p) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}
