/**
 * Shared computations for the pages resolution-analysis and compare-inverse: resolution metrics of
 * linear inverse operators (PSFs and CTFs in one place), simulated test scenarios with a known
 * truth, and scores of a source map against that truth.
 *
 * Conventions follow src/lib/dsp/inverse.ts: G is nChan × nSrc (µV per nA·m), positions in metres
 * (mesh.pos, where the leadfield lives), maps are per ico-4 vertex.
 */
import type { LinearInverse, GainMatrix } from './inverse';
import { filterPower } from './inverse';
import { eigSym } from './linalg';
import { labelVertices, simulateScalp, vertexNeighbors, type Leadfield, type SourceMesh } from '../data/sourceModel';

// --- Resolution metrics -----------------------------------------------------------------------

export interface ResolutionMaps {
  /** Peak localization error (m): distance from the source to the peak of |f|. */
  ple: Float64Array;
  /** Spatial dispersion (m): √(Σ d² f² / Σ f²) around the source (Molins et al., 2008). */
  sd: Float64Array;
  /** Overall amplitude Σ|f| (Hauk et al., 2011), divided by its maximum over the sources given. */
  oa: Float64Array;
}

/** Column j of R = K·G (the PSF of source j), written into `out`. */
function psfInto(inv: LinearInverse, gain: GainMatrix, j: number, g: Float64Array, out: Float64Array) {
  const { nChan, nSrc } = gain;
  for (let c = 0; c < nChan; c++) g[c] = gain.G[c * nSrc + j];
  const K = inv.K;
  for (let i = 0; i < inv.nSrc; i++) {
    let s = 0;
    const o = i * nChan;
    for (let c = 0; c < nChan; c++) s += K[o + c] * g[c];
    out[i] = s;
  }
}

/** Row i of R = K·G (the CTF of estimate i), written into `out`. */
function ctfInto(inv: LinearInverse, gain: GainMatrix, i: number, out: Float64Array) {
  const { nChan, nSrc } = gain;
  out.fill(0);
  const o = i * inv.nChan;
  for (let c = 0; c < nChan; c++) {
    const k = inv.K[o + c];
    if (k === 0) continue;
    const gc = c * nSrc;
    for (let j = 0; j < nSrc; j++) out[j] += k * gain.G[gc + j];
  }
}

/** Point-spread (column) or cross-talk (row) function of the resolution matrix K·G. */
export function resolutionFunction(inv: LinearInverse, gain: GainMatrix, j: number, kind: 'psf' | 'ctf'): Float64Array {
  const out = new Float64Array(gain.nSrc);
  if (kind === 'psf') psfInto(inv, gain, j, new Float64Array(gain.nChan), out);
  else ctfInto(inv, gain, j, out);
  return out;
}

/** PLE, SD and OA of one function f around source j (positions nSrc × 3, metres). */
export function functionMetrics(f: ArrayLike<number>, j: number, pos: ArrayLike<number>): { ple: number; sd: number; oa: number; relAmp: number } {
  let best = -1;
  let bi = 0;
  let num = 0;
  let den = 0;
  let oa = 0;
  const x = pos[3 * j];
  const y = pos[3 * j + 1];
  const z = pos[3 * j + 2];
  for (let i = 0; i < f.length; i++) {
    const a = Math.abs(f[i]);
    oa += a;
    if (a > best) {
      best = a;
      bi = i;
    }
    const w = f[i] * f[i];
    num += w * ((pos[3 * i] - x) ** 2 + (pos[3 * i + 1] - y) ** 2 + (pos[3 * i + 2] - z) ** 2);
    den += w;
  }
  const ple = Math.hypot(pos[3 * bi] - x, pos[3 * bi + 1] - y, pos[3 * bi + 2] - z);
  return { ple, sd: den > 0 ? Math.sqrt(num / den) : 0, oa, relAmp: best > 0 ? Math.abs(f[j]) / best : 0 };
}

/**
 * Resolution metrics of PSFs or CTFs for a set of sources (e.g. the 1284 ico-3 sources), each
 * function evaluated over all nSrc sources. Cost ≈ |sources| × nSrc × nChan.
 */
export function resolutionMaps(inv: LinearInverse, gain: GainMatrix, pos: ArrayLike<number>, sources: ArrayLike<number>, kind: 'psf' | 'ctf'): ResolutionMaps {
  const m = sources.length;
  const ple = new Float64Array(m);
  const sd = new Float64Array(m);
  const oa = new Float64Array(m);
  const f = new Float64Array(gain.nSrc);
  const g = new Float64Array(gain.nChan);
  for (let k = 0; k < m; k++) {
    const j = sources[k];
    if (kind === 'psf') psfInto(inv, gain, j, g, f);
    else ctfInto(inv, gain, j, f);
    const r = functionMetrics(f, j, pos);
    ple[k] = r.ple;
    sd[k] = r.sd;
    oa[k] = r.oa;
  }
  let mx = 0;
  for (let k = 0; k < m; k++) mx = Math.max(mx, oa[k]);
  if (mx > 0) for (let k = 0; k < m; k++) oa[k] /= mx;
  return { ple, sd, oa };
}

/** Pearson correlation of |a| and |b| (shape agreement of two maps). */
export function absCorrelation(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = a.length;
  let ma = 0;
  let mb = 0;
  for (let i = 0; i < n; i++) {
    ma += Math.abs(a[i]);
    mb += Math.abs(b[i]);
  }
  ma /= n;
  mb /= n;
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (let i = 0; i < n; i++) {
    const x = Math.abs(a[i]) - ma;
    const y = Math.abs(b[i]) - mb;
    sab += x * y;
    saa += x * x;
    sbb += y * y;
  }
  return sab / Math.sqrt(saa * sbb);
}

export function quantile(a: ArrayLike<number>, q: number): number {
  const s = Float64Array.from(a).sort();
  const p = q * (s.length - 1);
  const lo = Math.floor(p);
  const hi = Math.min(s.length - 1, lo + 1);
  return s[lo] + (p - lo) * (s[hi] - s[lo]);
}

// --- Geometry ---------------------------------------------------------------------------------

/** Area (m²) attributed to each vertex: a third of the area of its triangles, on mesh.pos. */
export function vertexAreas(mesh: SourceMesh): Float64Array {
  const P = mesh.pos;
  const A = new Float64Array(mesh.nVertices);
  const t = mesh.tris;
  for (let k = 0; k < t.length; k += 3) {
    const a = t[k];
    const b = t[k + 1];
    const c = t[k + 2];
    const ux = P[3 * b] - P[3 * a];
    const uy = P[3 * b + 1] - P[3 * a + 1];
    const uz = P[3 * b + 2] - P[3 * a + 2];
    const vx = P[3 * c] - P[3 * a];
    const vy = P[3 * c + 1] - P[3 * a + 1];
    const vz = P[3 * c + 2] - P[3 * a + 2];
    const area = 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
    A[a] += area / 3;
    A[b] += area / 3;
    A[c] += area / 3;
  }
  return A;
}

function dist(P: ArrayLike<number>, a: number, b: number): number {
  return Math.hypot(P[3 * a] - P[3 * b], P[3 * a + 1] - P[3 * b + 1], P[3 * a + 2] - P[3 * b + 2]);
}

/** Vertices within `radius` (m) of vertex c (Euclidean, on mesh.pos, same hemisphere). */
export function verticesWithin(mesh: SourceMesh, c: number, radius: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < mesh.nVertices; i++) if (mesh.hemi[i] === mesh.hemi[c] && dist(mesh.pos, i, c) <= radius) out.push(i);
  return out;
}

/** Squared norm of each leadfield column (sensitivity). */
export function columnNorms(lf: Leadfield): Float64Array {
  const out = new Float64Array(lf.nSrc);
  for (let c = 0; c < lf.nChan; c++) for (let j = 0; j < lf.nSrc; j++) out[j] += lf.G[c * lf.nSrc + j] ** 2;
  return out.map(Math.sqrt);
}

// --- Scenarios ----------------------------------------------------------------------------------

export type ScenarioId = 'focal' | 'deep' | 'two' | 'correlated' | 'close' | 'extended';

export const SCENARIO_LABEL: Record<ScenarioId, string> = {
  focal: 'One superficial source',
  deep: 'One deep source',
  two: 'Two sources, independent',
  correlated: 'Two sources, correlated',
  close: 'Two sources 3 cm apart',
  extended: 'One extended patch',
};

export interface Scenario {
  id: ScenarioId;
  /** Each true source: the vertices it covers (one for a point source). */
  sources: number[][];
  /** Correlation of the two time courses (two-source scenarios). */
  rho?: number;
}

/** The vertex of a label with the largest (most superficial) or smallest leadfield norm. */
export function extremeVertex(mesh: SourceMesh, norms: Float64Array, label: string, hemi: 'lh' | 'rh', which: 'max' | 'min'): number {
  const vs = labelVertices(mesh, label, hemi);
  let best = vs[0];
  for (const v of vs) if (which === 'max' ? norms[v] > norms[best] : norms[v] < norms[best]) best = v;
  return best;
}

/** Vertex of `label` closest to a target distance (m) from vertex a, among superficial ones. */
function vertexAtDistance(mesh: SourceMesh, norms: Float64Array, a: number, label: string, hemi: 'lh' | 'rh', d: number): number {
  const vs = labelVertices(mesh, label, hemi);
  const med = quantile(vs.map((v) => norms[v]), 0.5);
  let best = -1;
  let bestErr = Infinity;
  for (const v of vs) {
    if (norms[v] < med) continue;
    const e = Math.abs(dist(mesh.pos, a, v) - d);
    if (e < bestErr) {
      bestErr = e;
      best = v;
    }
  }
  return best;
}

/** The six arena scenarios, with vertices chosen deterministically from the anatomy. */
export function makeScenarios(mesh: SourceMesh, lfFixedAll: Leadfield): Record<ScenarioId, Scenario> {
  const norms = columnNorms(lfFixedAll);
  const focal = extremeVertex(mesh, norms, 'postcentral', 'lh', 'max');
  const deep = extremeVertex(mesh, norms, 'insula', 'lh', 'min');
  const audL = extremeVertex(mesh, norms, 'superiortemporal', 'lh', 'max');
  const audR = extremeVertex(mesh, norms, 'superiortemporal', 'rh', 'max');
  const closeA = extremeVertex(mesh, norms, 'supramarginal', 'lh', 'max');
  const closeB = vertexAtDistance(mesh, norms, closeA, 'precentral', 'lh', 0.03);
  const patchC = extremeVertex(mesh, norms, 'superiorparietal', 'lh', 'max');
  return {
    focal: { id: 'focal', sources: [[focal]] },
    deep: { id: 'deep', sources: [[deep]] },
    two: { id: 'two', sources: [[audL], [audR]], rho: 0 },
    correlated: { id: 'correlated', sources: [[audL], [audR]], rho: 0.95 },
    close: { id: 'close', sources: [[closeA], [closeB]], rho: 0 },
    extended: { id: 'extended', sources: [verticesWithin(mesh, patchC, 0.02)] },
  };
}

/** Example sources for the resolution demos, as in Hauk et al. (2011, Fig. 3): the occipital
 * pole, the top of the central sulcus and the insula, plus a medial (precuneus) source. */
export type ExampleId = 'occipital' | 'central' | 'insula' | 'medial';
export const EXAMPLE_LABEL: Record<ExampleId, string> = {
  occipital: 'Occipital (gyral crown)',
  central: 'Central sulcus (top)',
  insula: 'Insula (deep)',
  medial: 'Precuneus (medial)',
};
export function exampleVertices(mesh: SourceMesh, lfFixedAll: Leadfield): Record<ExampleId, number> {
  const norms = columnNorms(lfFixedAll);
  return {
    occipital: extremeVertex(mesh, norms, 'lateraloccipital', 'lh', 'max'),
    central: extremeVertex(mesh, norms, 'precentral', 'lh', 'max'),
    insula: extremeVertex(mesh, norms, 'insula', 'lh', 'min'),
    medial: extremeVertex(mesh, norms, 'precuneus', 'lh', 'min'),
  };
}

export const ARENA_SFREQ = 100;
export const ARENA_NTIMES = 300;

/**
 * Source time courses (nA·m): a 7 Hz burst for the first source; the second has its own 11 Hz
 * burst mixed with the first so that their correlation is ≈ rho. Patch vertices share one course.
 */
export function scenarioTimeCourses(sc: Scenario): Float64Array[] {
  const T = ARENA_NTIMES;
  const env = (t: number) => Math.sin((Math.PI * t) / (T - 1)) ** 2; // Hann envelope
  const a = Float64Array.from({ length: T }, (_, t) => env(t) * Math.sin((2 * Math.PI * 7 * t) / ARENA_SFREQ));
  if (sc.sources.length === 1) return [a];
  const b0 = Float64Array.from({ length: T }, (_, t) => env(t) * Math.sin((2 * Math.PI * 11 * t) / ARENA_SFREQ + 0.4));
  // Remove any overlap with a, equalize energy, then mix: b = rho·a + √(1−rho²)·b⊥.
  let ab = 0;
  let aa = 0;
  for (let t = 0; t < T; t++) {
    ab += a[t] * b0[t];
    aa += a[t] * a[t];
  }
  const bp = b0.map((v, t) => v - (ab / aa) * a[t]);
  let bb = 0;
  for (let t = 0; t < T; t++) bb += bp[t] * bp[t];
  const s = Math.sqrt(aa / bb);
  const rho = sc.rho ?? 0;
  const b = bp.map((v, t) => rho * a[t] + Math.sqrt(1 - rho * rho) * v * s);
  return [a, b];
}

/** Background noise covariance: distributed, uncorrelated cortical sources plus sensor noise of
 * equal total power (trace 2·nChan before the average reference). */
export function brainNoiseCov(lf: Leadfield, brainShare = 0.5): Float64Array {
  const n = lf.nChan;
  const C = new Float64Array(n * n);
  for (let a = 0; a < n; a++)
    for (let b = a; b < n; b++) {
      let s = 0;
      for (let j = 0; j < lf.nSrc; j++) s += lf.G[a * lf.nSrc + j] * lf.G[b * lf.nSrc + j];
      C[a * n + b] = C[b * n + a] = s;
    }
  let tr = 0;
  for (let a = 0; a < n; a++) tr += C[a * n + a];
  const f = (brainShare * n) / tr;
  for (let k = 0; k < n * n; k++) C[k] *= f;
  for (let a = 0; a < n; a++) C[a * n + a] += 1 - brainShare;
  return C;
}

/** Scalp topography (µV per unit of time course) of each source of a scenario: the sum of the
 * leadfield columns of its vertices × 10 nA·m / number of vertices. */
export function scenarioTopographies(lf: Leadfield, sc: Scenario): Float64Array[] {
  return sc.sources.map((vs) => {
    const a = new Float64Array(lf.nChan);
    for (const v of vs) for (let c = 0; c < lf.nChan; c++) a[c] += (lf.G[c * lf.nSrc + v] * 10) / vs.length;
    return a;
  });
}

/**
 * Expected second-moment matrix of the scalp data of a scenario (µV²): the signal part
 * (1/T) Σ_t x(t) x(t)ᵀ from the time courses, plus the noise covariance (average-referenced) scaled
 * so that RMS(signal) / RMS(noise) over all channels and samples equals `snr`. Using the exact
 * expectation (no random draw) makes every result reproducible.
 */
export function scenarioSecondMoment(lf: Leadfield, sc: Scenario, noiseCov: ArrayLike<number>, snr: number): { S: Float64Array; signal: Float64Array; noiseScale: number } {
  const n = lf.nChan;
  const tc = scenarioTimeCourses(sc);
  const topo = scenarioTopographies(lf, sc);
  const k = tc.length;
  const T = tc[0].length;
  const signal = new Float64Array(n * n);
  for (let p = 0; p < k; p++)
    for (let q = 0; q < k; q++) {
      let m = 0;
      for (let t = 0; t < T; t++) m += tc[p][t] * tc[q][t];
      m /= T;
      for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) signal[a * n + b] += m * topo[p][a] * topo[q][b];
    }
  const Cn = lf.reference === 'average' ? projectCovAvg(noiseCov, n) : Float64Array.from(noiseCov);
  let trS = 0;
  let trN = 0;
  for (let a = 0; a < n; a++) {
    trS += signal[a * n + a];
    trN += Cn[a * n + a];
  }
  const noiseScale = trS / trN / (snr * snr);
  const S = new Float64Array(n * n);
  for (let i = 0; i < n * n; i++) S[i] = signal[i] + noiseScale * Cn[i];
  return { S, signal, noiseScale };
}

function projectCovAvg(C: ArrayLike<number>, n: number): Float64Array {
  const r = new Float64Array(n);
  let all = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) r[i] += C[i * n + j];
    all += r[i];
    r[i] /= n;
  }
  all /= n * n;
  const out = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out[i * n + j] = C[i * n + j] - r[i] - r[j] + all;
  return out;
}

/**
 * n "virtual samples" M (n × n) with M Mᵀ = n·S: data with exactly the second moment S. Sparse
 * solvers such as MxNE depend on the data only through M Mᵀ (their cost is unchanged when the
 * time axis is rotated), so this gives the same estimate as any recording with that moment.
 */
export function virtualSamples(S: ArrayLike<number>, n: number): Float64Array[] {
  const { values, vectors } = eigSym(Float64Array.from(S), n);
  const M = Array.from({ length: n }, () => new Float64Array(n));
  for (let k = 0; k < n; k++) {
    const s = Math.sqrt(Math.max(values[k], 0) * n);
    for (let a = 0; a < n; a++) M[a][k] = vectors[a * n + k] * s;
  }
  return M;
}

/** Second-moment matrix (1/T) X Xᵀ of data[c][t] (no mean removal: the bursts have zero mean). */
export function secondMoment(data: ArrayLike<number>[]): Float64Array {
  const n = data.length;
  const T = data[0].length;
  const S = new Float64Array(n * n);
  for (let a = 0; a < n; a++)
    for (let b = a; b < n; b++) {
      let s = 0;
      const xa = data[a];
      const xb = data[b];
      for (let t = 0; t < T; t++) s += xa[t] * xb[t];
      S[a * n + b] = S[b * n + a] = s / T;
    }
  return S;
}

/** RMS over time of each source estimate: √diag(K S Kᵀ), normalized to its maximum. */
export function rmsMap(inv: LinearInverse, S: ArrayLike<number>): Float64Array {
  const p = filterPower(inv, S);
  let mx = 0;
  for (let i = 0; i < p.length; i++) {
    p[i] = Math.sqrt(Math.max(p[i], 0));
    mx = Math.max(mx, p[i]);
  }
  if (mx > 0) for (let i = 0; i < p.length; i++) p[i] /= mx;
  return p;
}

export interface MapScore {
  /** Distance (m) from the global peak to the nearest true source vertex. */
  peakError: number;
  /** For each true source: is there a local maximum within 2 cm that reaches half the global
   * maximum and stands out (at least twice the median of the map)? */
  found: boolean[];
  /** Area (m²) where the map is ≥ half its maximum. */
  areaHalfMax: number;
  /** Fraction of the half-maximum area that lies within 2 cm of a true source. */
  areaNearTruth: number;
}

/** Score a non-negative map (any scale) against the true sources. */
export function scoreMap(map: ArrayLike<number>, mesh: SourceMesh, sources: number[][], areas: Float64Array, neighbors?: number[][]): MapScore {
  const nb = neighbors ?? vertexNeighbors(mesh);
  const P = mesh.pos;
  const n = map.length;
  let mx = 0;
  let pk = 0;
  for (let i = 0; i < n; i++)
    if (map[i] > mx) {
      mx = map[i];
      pk = i;
    }
  const all = sources.flat();
  const nearest = (i: number) => {
    let d = Infinity;
    for (const v of all) d = Math.min(d, dist(P, i, v));
    return d;
  };
  if (!(mx > 0)) return { peakError: NaN, found: sources.map(() => false), areaHalfMax: 0, areaNearTruth: 0 };
  const peakError = nearest(pk);
  const isLocalMax = (i: number) => nb[i].every((k) => map[k] <= map[i]);
  const med = quantile(map, 0.5);
  const found = sources.map((vs) => {
    for (let i = 0; i < n; i++) {
      if (map[i] < 0.5 * mx || map[i] < 2 * med) continue;
      let d = Infinity;
      for (const v of vs) d = Math.min(d, dist(P, i, v));
      if (d <= 0.02 && isLocalMax(i)) return true;
    }
    return false;
  });
  let area = 0;
  let near = 0;
  for (let i = 0; i < n; i++)
    if (map[i] >= 0.5 * mx) {
      area += areas[i];
      if (nearest(i) <= 0.02) near += areas[i];
    }
  return { peakError, found, areaHalfMax: area, areaNearTruth: area > 0 ? near / area : 0 };
}

// --- The arena ----------------------------------------------------------------------------------

export type ArenaMethod = 'MNE' | 'dSPM' | 'sLORETA' | 'eLORETA' | 'LCMV' | 'MxNE';
export const ARENA_METHODS: ArenaMethod[] = ['MNE', 'dSPM', 'sLORETA', 'eLORETA', 'LCMV', 'MxNE'];
export type ArenaData = 'recording' | 'exact';
/** MxNE regularization (percent of α_max) and time decimation used in the arena. */
export const ARENA_MXNE_ALPHA = 50;
export const ARENA_MXNE_DECIM = 6;

export interface ArenaResult {
  method: ArenaMethod;
  /** RMS map normalized to its maximum (5124 values). */
  map: Float64Array;
  score: MapScore;
}

/**
 * Run every arena method on one scenario. `minNorm` holds the four minimum-norm operators built
 * with the same noise covariance (they do not depend on the data). With data = 'recording', one
 * 3 s recording (300 samples) with coloured noise drawn with `seed`; with 'exact', the exact second
 * moment (as if the recording were infinitely long).
 */
export function runArena(
  lf: Leadfield,
  noiseCov: Float64Array,
  minNorm: Record<'MNE' | 'dSPM' | 'sLORETA' | 'eLORETA', LinearInverse>,
  sc: Scenario,
  snr: number,
  data: ArenaData,
  seed: number,
  mesh: SourceMesh,
  areas: Float64Array,
  neighbors: number[][],
  makeLcmvFn: (gain: GainMatrix, dataCov: Float64Array, noiseCov: Float64Array) => LinearInverse,
  mxneFn: (gain: GainMatrix, noiseCov: Float64Array, data: Float64Array[]) => { rms: Float64Array },
): ArenaResult[] {
  const gain: GainMatrix = { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc };
  let S: Float64Array;
  let mxData: Float64Array[];
  if (data === 'exact') {
    S = scenarioSecondMoment(lf, sc, noiseCov, snr).S;
    mxData = virtualSamples(S, lf.nChan);
  } else {
    const rec = simulateScenario(lf, sc, noiseCov, snr, seed);
    S = secondMoment(rec);
    mxData = rec.map((r) => r.filter((_, t) => t % ARENA_MXNE_DECIM === 0));
  }
  const out: ArenaResult[] = [];
  for (const m of ARENA_METHODS) {
    let map: Float64Array;
    if (m === 'LCMV') map = rmsMap(makeLcmvFn(gain, S, noiseCov), S);
    else if (m === 'MxNE') {
      const r = mxneFn(gain, noiseCov, mxData).rms;
      let mx = 0;
      for (let i = 0; i < r.length; i++) mx = Math.max(mx, r[i]);
      map = mx > 0 ? r.map((v) => v / mx) : Float64Array.from(r);
    } else map = rmsMap(minNorm[m], S);
    out.push({ method: m, map, score: scoreMap(map, mesh, sc.sources, areas, neighbors) });
  }
  return out;
}

/** One recording of a scenario (µV, average-referenced) with coloured noise at a sensor SNR. */
export function simulateScenario(lf: Leadfield, sc: Scenario, noiseCov: ArrayLike<number>, snr: number, seed = 1): Float64Array[] {
  const tc = scenarioTimeCourses(sc);
  const src = sc.sources.flatMap((vs, k) => vs.map((v) => ({ index: v, amplitude: tc[k].map((x) => (10 * x) / vs.length) })));
  return simulateScalp(lf, src, { nTimes: ARENA_NTIMES, snr, noise: noiseCov, seed }).data;
}

// --- Real data: an ERP difference wave ---------------------------------------------------------

export interface ErpInverseInputs {
  /** Grand-average difference, mean over the window, one value per channel (µV). */
  x: Float64Array;
  /** The grand-average difference over the window's samples, [channel][sample] (µV). */
  xs: Float64Array[];
  /** Noise covariance of the grand average (µV²): baseline covariance of the per-participant
   * difference waves, divided by the number of participants. */
  noiseCov: Float64Array;
  /** Data covariance for LCMV (µV²): covariance of the per-participant difference waves over
   * `covMs`, divided by the number of participants. */
  dataCov: Float64Array;
  nSubjects: number;
}

/**
 * Inputs for source estimates of a grand-average difference wave from per-participant averages
 * diff[s][c][t] (µV) with time axis `times` (s). Second moments, not covariances: the waves are
 * baseline-corrected, so their mean over the baseline is zero by construction.
 */
export function erpInverseInputs(diff: ArrayLike<number>[][], times: ArrayLike<number>, windowMs: [number, number], baselineMs: [number, number], covMs: [number, number]): ErpInverseInputs {
  const nS = diff.length;
  const nC = diff[0].length;
  const nT = times.length;
  const inWin = (t: number, w: [number, number]) => 1000 * t >= w[0] - 1e-9 && 1000 * t <= w[1] + 1e-9;
  const idxWin = Array.from({ length: nT }, (_, t) => t).filter((t) => inWin(times[t], windowMs));
  const xs = Array.from({ length: nC }, (_, c) => Float64Array.from(idxWin, (t) => diff.reduce((a, d) => a + d[c][t], 0) / nS));
  const x = Float64Array.from(xs, (r) => r.reduce((a, b) => a + b, 0) / r.length);
  const moment = (w: [number, number]) => {
    const C = new Float64Array(nC * nC);
    let n = 0;
    for (const d of diff)
      for (let t = 0; t < nT; t++) {
        if (!inWin(times[t], w)) continue;
        n++;
        for (let a = 0; a < nC; a++) for (let b = a; b < nC; b++) C[a * nC + b] += d[a][t] * d[b][t];
      }
    for (let a = 0; a < nC; a++)
      for (let b = a; b < nC; b++) {
        C[a * nC + b] /= n * nS;
        C[b * nC + a] = C[a * nC + b];
      }
    return C;
  };
  return { x, xs, noiseCov: moment(baselineMs), dataCov: moment(covMs), nSubjects: nS };
}
