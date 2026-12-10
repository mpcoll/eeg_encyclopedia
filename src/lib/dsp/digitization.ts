/**
 * Geometry for electrode digitization and coregistration (Electrode digitization page).
 *
 * - fitMatched: least-squares rigid (optionally uniformly scaled) transform between matched point
 *   sets, with weights: the closed-form quaternion solution of Horn (1987), as MNE-Python's
 *   mne.transforms.fit_matched_points (analytical path) computes it, including its scale formula.
 * - icp: iterative closest point coregistration of digitized fiducials and head-shape points to a
 *   scalp surface (a point cloud), in the scheme of MNE's Coregistration.fit_icp: at each iteration
 *   every head-shape point is paired with its nearest scalp point, and one weighted matched-point fit
 *   is solved for fiducials (default weights LPA 1, nasion 10, RPA 1) and head-shape points (1).
 *   Fixed number of iterations (MNE may stop earlier once the changes are small).
 * - NearestGrid: exact nearest-neighbour search in a voxel grid.
 *
 * Units: millimetres throughout. Points are [x, y, z] in MNE's head frame (+x towards RPA,
 * +y towards the nasion, +z up) unless said otherwise.
 */
import { eigSym } from './linalg';

export type V3 = [number, number, number];

/** p ↦ s·R·p + t, with R row-major 3×3. */
export interface Similarity {
  R: Float64Array;
  t: V3;
  s: number;
}

export const IDENTITY: Similarity = { R: Float64Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1]), t: [0, 0, 0], s: 1 };

export function applyT(T: Similarity, p: V3): V3 {
  const { R, t, s } = T;
  return [
    s * (R[0] * p[0] + R[1] * p[1] + R[2] * p[2]) + t[0],
    s * (R[3] * p[0] + R[4] * p[1] + R[5] * p[2]) + t[1],
    s * (R[6] * p[0] + R[7] * p[1] + R[8] * p[2]) + t[2],
  ];
}

/** Composition: (a ∘ b)(p) = a(b(p)). */
export function composeT(a: Similarity, b: Similarity): Similarity {
  const R = new Float64Array(9);
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) R[i * 3 + j] = a.R[i * 3] * b.R[j] + a.R[i * 3 + 1] * b.R[3 + j] + a.R[i * 3 + 2] * b.R[6 + j];
  const tb = applyT({ R: a.R, t: [0, 0, 0], s: a.s }, b.t);
  return { R, t: [tb[0] + a.t[0], tb[1] + a.t[1], tb[2] + a.t[2]], s: a.s * b.s };
}

export function dist(a: V3, b: V3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

/** Rotation matrix (row-major) from a unit quaternion (w, x, y, z). */
export function quatToR(w: number, x: number, y: number, z: number): Float64Array {
  return Float64Array.from([
    w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z,
  ]);
}

/** Rotation angle of R in degrees (0 = no rotation). */
export function rotationAngleDeg(R: ArrayLike<number>): number {
  const c = Math.max(-1, Math.min(1, (R[0] + R[4] + R[8] - 1) / 2));
  return (Math.acos(c) * 180) / Math.PI;
}

/**
 * Weighted least-squares transform taking src onto tgt: minimizes Σ wᵢ‖s·R·srcᵢ + t − tgtᵢ‖².
 * With scale, s = sqrt(Σ wᵢ‖tgtᵢ − t̄‖² / Σ wᵢ‖srcᵢ − s̄‖²) (Horn's symmetric formula, as in MNE).
 */
export function fitMatched(src: V3[], tgt: V3[], opts: { weights?: ArrayLike<number>; scale?: boolean } = {}): Similarity {
  const n = src.length;
  if (n !== tgt.length || n === 0) throw new Error('fitMatched: point sets must have the same, non-zero length');
  const w = new Float64Array(n);
  let wsum = 0;
  for (let i = 0; i < n; i++) {
    w[i] = opts.weights ? opts.weights[i] : 1;
    wsum += w[i];
  }
  for (let i = 0; i < n; i++) w[i] /= wsum;
  const mp: V3 = [0, 0, 0];
  const mx: V3 = [0, 0, 0];
  for (let i = 0; i < n; i++)
    for (let k = 0; k < 3; k++) {
      mp[k] += w[i] * src[i][k];
      mx[k] += w[i] * tgt[i][k];
    }
  // Σ_px = Σ wᵢ pᵢ xᵢᵀ − μp μxᵀ
  const S = new Float64Array(9);
  for (let i = 0; i < n; i++)
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) S[a * 3 + b] += w[i] * src[i][a] * tgt[i][b];
  for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) S[a * 3 + b] -= mp[a] * mx[b];
  const tr = S[0] + S[4] + S[8];
  const D = [S[5] - S[7], S[6] - S[2], S[1] - S[3]];
  const Q = new Float64Array(16);
  Q[0] = tr;
  for (let k = 0; k < 3; k++) {
    Q[k + 1] = D[k];
    Q[(k + 1) * 4] = D[k];
  }
  for (let a = 0; a < 3; a++)
    for (let b = 0; b < 3; b++) Q[(a + 1) * 4 + (b + 1)] = S[a * 3 + b] + S[b * 3 + a] - (a === b ? tr : 0);
  const { vectors } = eigSym(Q, 4, 1e-15, 100); // descending; eigenvectors as columns
  let q = [vectors[0], vectors[4], vectors[8], vectors[12]];
  if (q[0] < 0) q = q.map((v) => -v);
  const qn = Math.hypot(q[0], q[1], q[2], q[3]);
  const R = quatToR(q[0] / qn, q[1] / qn, q[2] / qn, q[3] / qn);
  let s = 1;
  if (opts.scale) {
    let dx = 0;
    let dp = 0;
    for (let i = 0; i < n; i++)
      for (let k = 0; k < 3; k++) {
        dx += w[i] * (tgt[i][k] - mx[k]) ** 2;
        dp += w[i] * (src[i][k] - mp[k]) ** 2;
      }
    s = Math.sqrt(dx / dp);
  }
  const Rm = applyT({ R, t: [0, 0, 0], s }, mp);
  return { R, t: [mx[0] - Rm[0], mx[1] - Rm[1], mx[2] - Rm[2]], s };
}

/** Exact nearest-neighbour queries on a fixed point cloud, with a uniform voxel grid. */
export class NearestGrid {
  private cells = new Map<string, number[]>();
  private lo: V3;
  constructor(public points: V3[], private cell = 8) {
    this.lo = [Infinity, Infinity, Infinity];
    for (const p of points) for (let k = 0; k < 3; k++) this.lo[k] = Math.min(this.lo[k], p[k]);
    points.forEach((p, i) => {
      const key = this.key(this.idx(p));
      const c = this.cells.get(key);
      if (c) c.push(i);
      else this.cells.set(key, [i]);
    });
  }
  private idx(p: V3): V3 {
    return [Math.floor((p[0] - this.lo[0]) / this.cell), Math.floor((p[1] - this.lo[1]) / this.cell), Math.floor((p[2] - this.lo[2]) / this.cell)];
  }
  private key(c: V3) {
    return `${c[0]},${c[1]},${c[2]}`;
  }
  /** Index of and distance to the nearest point (ties: lowest index). */
  nearest(p: V3): { index: number; dist: number } {
    const c = this.idx(p);
    let best = -1;
    let bestD = Infinity;
    for (let r = 0; r < 1000; r++) {
      // search the shell of cells at Chebyshev distance r
      for (let i = -r; i <= r; i++)
        for (let j = -r; j <= r; j++)
          for (let k = -r; k <= r; k++) {
            if (Math.max(Math.abs(i), Math.abs(j), Math.abs(k)) !== r) continue;
            const pts = this.cells.get(this.key([c[0] + i, c[1] + j, c[2] + k]));
            if (!pts) continue;
            for (const q of pts) {
              const d = dist(p, this.points[q]);
              if (d < bestD || (d === bestD && q < best)) {
                bestD = d;
                best = q;
              }
            }
          }
      // every point in shells beyond r is at least r·cell away
      if (best >= 0 && bestD <= r * this.cell) break;
      if (r > 0 && this.cells.size > 0 && best < 0 && r * this.cell > 1e4) break;
    }
    return { index: best, dist: bestD };
  }
}

export interface Fiducials {
  lpa: V3;
  nasion: V3;
  rpa: V3;
}

export const FID_ORDER = ['lpa', 'nasion', 'rpa'] as const;
export const MNE_FID_WEIGHTS = { lpa: 1, nasion: 10, rpa: 1 };

const fidList = (f: Fiducials): V3[] => FID_ORDER.map((k) => f[k]);

/** Fiducial-only coregistration: digitized fiducials onto the MRI fiducials (MNE's fit_fiducials). */
export function fitFiducials(dig: Fiducials, mri: Fiducials, weights = MNE_FID_WEIGHTS): Similarity {
  return fitMatched(fidList(dig), fidList(mri), { weights: FID_ORDER.map((k) => weights[k]) });
}

/**
 * ICP coregistration: maps digitized points (head frame of the digitizer) onto the MRI. Starts from
 * the fiducial fit; each iteration pairs every transformed head-shape point with its nearest scalp
 * point and solves one weighted fit with the fiducials.
 */
export function icp(
  dig: { fid: Fiducials; hsp: V3[] },
  mri: { fid: Fiducials; surface: NearestGrid },
  opts: { nIter?: number; fidWeights?: typeof MNE_FID_WEIGHTS; hspWeight?: number; useFiducials?: boolean; init?: Similarity } = {},
): Similarity {
  const { nIter = 20, fidWeights = MNE_FID_WEIGHTS, hspWeight = 1, useFiducials = true } = opts;
  let T = opts.init ?? fitFiducials(dig.fid, mri.fid, fidWeights);
  const srcFid = fidList(dig.fid);
  const tgtFid = fidList(mri.fid);
  for (let it = 0; it < nIter; it++) {
    const src: V3[] = [];
    const tgt: V3[] = [];
    const w: number[] = [];
    if (useFiducials)
      FID_ORDER.forEach((k, i) => {
        src.push(srcFid[i]);
        tgt.push(tgtFid[i]);
        w.push(fidWeights[k]);
      });
    for (const p of dig.hsp) {
      const q = mri.surface.points[mri.surface.nearest(applyT(T, p)).index];
      src.push(p);
      tgt.push(q);
      w.push(hspWeight);
    }
    T = fitMatched(src, tgt, { weights: w });
  }
  return T;
}

/** Distances |T(p) − p| for each point (the error of electrodes that were measured exactly). */
export function displacements(T: Similarity, pts: V3[]): number[] {
  return pts.map((p) => dist(applyT(T, p), p));
}

/** Least-squares sphere through points (algebraic fit). */
export function fitSphere(pts: V3[]): { centre: V3; radius: number } {
  // Solve [2x 2y 2z 1]·[cx cy cz d]ᵀ = x²+y²+z² in least squares via normal equations.
  const A = new Float64Array(16);
  const b = new Float64Array(4);
  for (const p of pts) {
    const row = [2 * p[0], 2 * p[1], 2 * p[2], 1];
    const rhs = p[0] ** 2 + p[1] ** 2 + p[2] ** 2;
    for (let i = 0; i < 4; i++) {
      b[i] += row[i] * rhs;
      for (let j = 0; j < 4; j++) A[i * 4 + j] += row[i] * row[j];
    }
  }
  const x = solve4(A, b);
  const centre: V3 = [x[0], x[1], x[2]];
  return { centre, radius: Math.sqrt(x[3] + centre[0] ** 2 + centre[1] ** 2 + centre[2] ** 2) };
}

function solve4(A: Float64Array, b: Float64Array): Float64Array {
  const n = 4;
  const M = Float64Array.from(A);
  const v = Float64Array.from(b);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r * n + c]) > Math.abs(M[p * n + c])) p = r;
    if (p !== c) {
      for (let k = 0; k < n; k++) [M[c * n + k], M[p * n + k]] = [M[p * n + k], M[c * n + k]];
      [v[c], v[p]] = [v[p], v[c]];
    }
    for (let r = c + 1; r < n; r++) {
      const f = M[r * n + c] / M[c * n + c];
      for (let k = c; k < n; k++) M[r * n + k] -= f * M[c * n + k];
      v[r] -= f * v[c];
    }
  }
  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let s = v[r];
    for (let k = r + 1; k < n; k++) s -= M[r * n + k] * x[k];
    x[r] = s / M[r * n + r];
  }
  return x;
}

/**
 * Top view: azimuthal equidistant projection about +z from a centre, in units where the head
 * outline (90° from the vertex) is at radius 0.75 (the map goes to 120°, as HeadMap).
 */
export function projectTop(p: V3, centre: V3): [number, number] {
  const d: V3 = [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
  const r = Math.hypot(d[0], d[1], d[2]);
  const th = Math.acos(Math.max(-1, Math.min(1, d[2] / r)));
  const h = Math.hypot(d[0], d[1]);
  const rho = th / ((120 * Math.PI) / 180);
  return h > 0 ? [(d[0] / h) * rho, (d[1] / h) * rho] : [0, 0];
}

/** mean, median, max */
export function summary(v: number[]): { mean: number; median: number; max: number } {
  const s = [...v].sort((a, b) => a - b);
  const n = s.length;
  return {
    mean: v.reduce((a, b) => a + b, 0) / n,
    median: n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]),
    max: s[n - 1],
  };
}
