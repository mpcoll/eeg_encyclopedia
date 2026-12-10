/**
 * Electrode-position errors and source localization (page: Electrode positions and coregistration).
 *
 * To isolate the effect of wrong electrode positions, data are simulated and inverted with the
 * same head model, a four-shell sphere fitted to the template's electrodes, so that the only
 * difference between the two is where the electrodes are. The sphere is MNE's default
 * (mne.make_sphere_model(r0, head_radius): brain, CSF, skull and scalp at 0.90/0.92/0.97/1.00 of the
 * radius, 0.33/1.0/0.004/0.33 S/m), computed with the Berg–Scherg approximation in sphereEEG.ts.
 * Electrodes sit on the outer sphere; sources are the fsaverage ico-4 vertices (white surface),
 * oriented normal to the cortex. A misplaced cap is modelled as a rotation of every electrode about
 * the sphere's centre (the cap slides over the scalp) or as independent random errors per electrode.
 *
 * Checked against MNE-Python in __tests__/coregError.test.ts (fixtures from
 * data/scripts/make_coregistration_data.py, which also repeats the analysis with the template's
 * BEM head model).
 */
import { FOUR_SHELL, HEAD_RADIUS, spherePotential, type Vec3 } from './sphereEEG';
import { makeMinNorm, type LinearInverse, type MinNormMethod } from './inverse';
import { gaussian, rng } from './random';
import type { SourceMesh } from '../data/sourceModel';
import { electrodeIndices } from '../data/sourceModel';

export type CapError = 'backward' | 'right' | 'twist' | 'jitter';

export const CAP_ERROR_LABELS: Record<CapError, string> = {
  backward: 'Slid backward',
  right: 'Slid to the right',
  twist: 'Twisted',
  jitter: 'Random errors',
};

/** Rotation matrix (row-major 3 × 3) for a cap error of `d` metres on a sphere of radius `R`. */
export function capRotation(kind: Exclude<CapError, 'jitter'>, d: number, R: number): number[] {
  const t = d / R;
  const c = Math.cos(t);
  const s = Math.sin(t);
  // MRI coordinates: +x right, +y anterior, +z superior.
  if (kind === 'backward') return [1, 0, 0, 0, c, -s, 0, s, c]; // about x: the vertex moves to −y
  if (kind === 'right') return [c, 0, s, 0, 1, 0, -s, 0, c]; // about y: the vertex moves to +x
  return [c, -s, 0, s, c, 0, 0, 0, 1]; // about z: the nasion moves to −x (counter-clockwise from above)
}

/**
 * Displaced electrode directions (unit vectors from the sphere centre). For rotations `d` is the
 * displacement of an electrode at the vertex (backward, right) or on the equator (twist); for
 * 'jitter' it is the standard deviation of an independent displacement of each electrode in each
 * of the two directions along the scalp (mulberry32 + Box–Muller with the given seed).
 */
export function displaceElectrodes(u: Vec3[], kind: CapError, d: number, R: number, seed = 1): Vec3[] {
  if (kind !== 'jitter') {
    const M = capRotation(kind, d, R);
    return u.map((v) => [
      M[0] * v[0] + M[1] * v[1] + M[2] * v[2],
      M[3] * v[0] + M[4] * v[1] + M[5] * v[2],
      M[6] * v[0] + M[7] * v[1] + M[8] * v[2],
    ]);
  }
  const g = gaussian(rng(seed));
  return u.map((v) => {
    // Tangent basis: e1 ⟂ v in the horizontal plane (or along x at the poles), e2 = v × e1.
    let e1: Vec3 = [-v[1], v[0], 0];
    let n = Math.hypot(e1[0], e1[1]);
    if (n < 1e-9) {
      e1 = [1, 0, 0];
      n = 1;
    }
    e1 = [e1[0] / n, e1[1] / n, 0];
    const e2: Vec3 = [v[1] * e1[2] - v[2] * e1[1], v[2] * e1[0] - v[0] * e1[2], v[0] * e1[1] - v[1] * e1[0]];
    const a = g() * d;
    const b = g() * d;
    const w: Vec3 = [v[0] * R + a * e1[0] + b * e2[0], v[1] * R + a * e1[1] + b * e2[1], v[2] * R + a * e1[2] + b * e2[2]];
    const m = Math.hypot(w[0], w[1], w[2]);
    return [w[0] / m, w[1] / m, w[2] / m];
  });
}

/** Mean distance (m) along the sphere surface between two sets of electrode directions. */
export function meanElectrodeError(u0: Vec3[], u1: Vec3[], R: number): number {
  let s = 0;
  for (let i = 0; i < u0.length; i++) {
    const c = Math.min(1, Math.max(-1, u0[i][0] * u1[i][0] + u0[i][1] * u1[i][1] + u0[i][2] * u1[i][2]));
    s += Math.acos(c) * R;
  }
  return s / u0.length;
}

export interface SphereGain {
  G: Float64Array;
  nChan: number;
  nSrc: number;
}

/**
 * Fixed-orientation EEG gain (µV per nA·m) of the four-shell sphere centred at `centre` with outer
 * radius `R` (m), for electrodes at centre + R·u and the given source vertices (default: all), with
 * the average reference over these electrodes (or none).
 */
export function sphereGain(mesh: SourceMesh, centre: Vec3, R: number, u: Vec3[], sources?: ArrayLike<number>, reference: 'average' | 'none' = 'average'): SphereGain {
  const s = HEAD_RADIUS / R; // sphereEEG.ts works on a 9 cm sphere: scale the geometry, then the potential by s²
  const els: Vec3[] = u.map((v) => [v[0] * HEAD_RADIUS, v[1] * HEAD_RADIUS, v[2] * HEAD_RADIUS]);
  const nSrc = sources ? sources.length : mesh.nVertices;
  const nChan = u.length;
  const G = new Float64Array(nChan * nSrc);
  const scale = s * s * 1e-3; // V per A·m → µV per nA·m
  for (let k = 0; k < nSrc; k++) {
    const j = sources ? sources[k] : k;
    const p: Vec3 = [(mesh.pos[3 * j] - centre[0]) * s, (mesh.pos[3 * j + 1] - centre[1]) * s, (mesh.pos[3 * j + 2] - centre[2]) * s];
    const q: Vec3 = [mesh.normals[3 * j], mesh.normals[3 * j + 1], mesh.normals[3 * j + 2]];
    const v = spherePotential(p, q, els, FOUR_SHELL);
    let mean = 0;
    if (reference === 'average') {
      for (let c = 0; c < nChan; c++) mean += v[c];
      mean /= nChan;
    }
    for (let c = 0; c < nChan; c++) G[c * nSrc + k] = (v[c] - mean) * scale;
  }
  return { G, nChan, nSrc };
}

/** Column k of a gain matrix. */
export function gainColumn(g: SphereGain, k: number): Float64Array {
  const out = new Float64Array(g.nChan);
  for (let c = 0; c < g.nChan; c++) out[c] = g.G[c * g.nSrc + k];
  return out;
}

/** Index of the largest |value|. */
export function peakIndex(f: ArrayLike<number>): number {
  let best = -1;
  let bi = 0;
  for (let i = 0; i < f.length; i++) {
    const a = Math.abs(f[i]);
    if (a > best) {
      best = a;
      bi = i;
    }
  }
  return bi;
}

function dist(pos: ArrayLike<number>, a: number, b: number): number {
  return Math.hypot(pos[3 * a] - pos[3 * b], pos[3 * a + 1] - pos[3 * b + 1], pos[3 * a + 2] - pos[3 * b + 2]);
}

export interface CoregModel {
  mesh: SourceMesh;
  channels: string[];
  centre: Vec3;
  R: number;
  /** Template (assumed) electrode directions. */
  u: Vec3[];
  /** Gain with the template positions, all 5124 sources. */
  gain: SphereGain;
  inv: LinearInverse;
  method: MinNormMethod;
}

const models = new Map<string, CoregModel>();

/** The template-position forward model and inverse operator (identity noise covariance, λ² = 1/9,
 * depth weighting 0.8 except for eLORETA); cached per montage and method. */
export function coregModel(mesh: SourceMesh, channels: string[], method: MinNormMethod): CoregModel {
  const key = `${channels.join(',')}|${method}`;
  let m = models.get(key);
  if (m) return m;
  const centre = mesh.meta.electrodes.sphere_centre as Vec3;
  const R = mesh.meta.electrodes.sphere_radius;
  const idx = electrodeIndices(mesh, channels);
  const u: Vec3[] = idx.map((e) => [mesh.electrodes.u[3 * e], mesh.electrodes.u[3 * e + 1], mesh.electrodes.u[3 * e + 2]]);
  const gain = sphereGain(mesh, centre, R, u);
  const n = channels.length;
  const C = new Float64Array(n * n);
  for (let i = 0; i < n; i++) C[i * n + i] = 1;
  const inv = makeMinNorm(gain, C, method, { lambda2: 1 / 9 });
  m = { mesh, channels, centre, R, u, gain, inv, method };
  models.set(key, m);
  return m;
}

/** Noise-free estimate of a unit source at vertex j when the electrodes really sit at `uTrue`
 * but the inverse assumes the template positions. */
export function estimateWithError(m: CoregModel, j: number, uTrue: Vec3[]): Float64Array {
  const g = sphereGain(m.mesh, m.centre, m.R, uTrue, [j]);
  return m.inv.apply(g.G);
}

export interface CortexError {
  /** Distance (m) from the true source to the estimate's peak, template = true positions. */
  ple0: Float32Array;
  /** The same with the electrodes really at the displaced positions. */
  ple: Float32Array;
  /** Distance (m) between the two peaks: the displacement caused by the position error alone. */
  shift: Float32Array;
}

const ple0Cache = new Map<string, { peak: Int32Array; ple: Float32Array }>();

/**
 * Localization error over a set of sources (e.g. the 1284 ico-3 vertices), computed in chunks so
 * the page stays responsive. Resolves to null if `signal.aborted` becomes true.
 */
export async function cortexError(m: CoregModel, uTrue: Vec3[], sources: ArrayLike<number>, opts: { chunk?: number; onProgress?: (f: number) => void; signal?: { aborted: boolean } } = {}): Promise<CortexError | null> {
  const nS = sources.length;
  const chunk = opts.chunk ?? 64;
  const key = `${m.channels.join(',')}|${m.method}|${nS}|${sources[0]}|${sources[nS - 1]}`;
  let base = ple0Cache.get(key);
  const pos = m.mesh.pos;
  const out: CortexError = { ple0: new Float32Array(nS), ple: new Float32Array(nS), shift: new Float32Array(nS) };
  const needBase = !base;
  if (needBase) base = { peak: new Int32Array(nS), ple: new Float32Array(nS) };
  const gd = sphereGain(m.mesh, m.centre, m.R, uTrue, sources);
  const g = new Float64Array(m.gain.nChan);
  for (let k0 = 0; k0 < nS; k0 += chunk) {
    if (opts.signal?.aborted) return null;
    const k1 = Math.min(nS, k0 + chunk);
    for (let k = k0; k < k1; k++) {
      const j = sources[k];
      if (needBase) {
        for (let c = 0; c < g.length; c++) g[c] = m.gain.G[c * m.gain.nSrc + j];
        const p0 = peakIndex(m.inv.apply(g));
        base!.peak[k] = p0;
        base!.ple[k] = dist(pos, p0, j);
      }
      for (let c = 0; c < g.length; c++) g[c] = gd.G[c * nS + k];
      const p = peakIndex(m.inv.apply(g));
      out.ple0[k] = base!.ple[k];
      out.ple[k] = dist(pos, p, j);
      out.shift[k] = dist(pos, p, base!.peak[k]);
    }
    opts.onProgress?.(k1 / nS);
    await new Promise((r) => setTimeout(r, 0));
  }
  if (needBase) ple0Cache.set(key, base!);
  return out;
}

/** Median of an array. */
export function median(a: ArrayLike<number>): number {
  const s = Float64Array.from(a).sort();
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

/** Distance (m) of each source vertex from the sphere centre. */
export function sourceRadius(mesh: SourceMesh, centre: Vec3, sources: ArrayLike<number>): Float32Array {
  const out = new Float32Array(sources.length);
  for (let k = 0; k < sources.length; k++) {
    const j = sources[k];
    out[k] = Math.hypot(mesh.pos[3 * j] - centre[0], mesh.pos[3 * j + 1] - centre[1], mesh.pos[3 * j + 2] - centre[2]);
  }
  return out;
}
