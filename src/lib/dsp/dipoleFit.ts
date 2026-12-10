/**
 * Equivalent current dipole fitting for the source/dipole-fitting page.
 *
 * Data y (nChan × nT, average-referenced, µV) are explained by k dipoles at positions r_1..r_k with
 * moments q_i(t) (nA·m): y ≈ Σ G(r_i) q_i. For given positions the moments are linear and are found
 * by least squares; the positions are found by a grid scan followed by a Nelder–Mead simplex on
 * trilinearly interpolated leadfields (src/lib/data/sourceVolume.ts). Goodness of fit (GOF) is
 * 1 − ‖residual‖² / ‖y‖² (MNE's definition on whitened data; with equal noise on every channel, as
 * here, whitening only rescales). No noise covariance is used: the demos assume white sensor noise.
 */
import { interpColumns, gridColumns, mirrorPoint, type Vec3, type VolumeLeadfield } from '../data/sourceVolume';
import { rng } from './random';

/** Least squares A x = Y for a tall A (m × n, n ≤ ~12) and Y (m × T), by Householder QR.
 * Returns coefficients X (n × T, row-major), the residual sum of squares and the rank used. */
export function lstsq(A: ArrayLike<number>, m: number, n: number, Y: ArrayLike<number>, T: number): { X: Float64Array; rss: number; rank: number } {
  const R = Float64Array.from(A as ArrayLike<number>);
  const B = Float64Array.from(Y as ArrayLike<number>);
  const v = new Float64Array(m);
  let maxDiag = 0;
  const diag = new Float64Array(n);
  for (let k = 0; k < Math.min(n, m); k++) {
    let norm = 0;
    for (let i = k; i < m; i++) norm += R[i * n + k] ** 2;
    norm = Math.sqrt(norm);
    if (norm === 0) {
      diag[k] = 0;
      continue;
    }
    const alpha = R[k * n + k] > 0 ? -norm : norm;
    for (let i = 0; i < m; i++) v[i] = i < k ? 0 : R[i * n + k];
    v[k] -= alpha;
    let vv = 0;
    for (let i = k; i < m; i++) vv += v[i] * v[i];
    if (vv === 0) continue;
    for (let j = k; j < n; j++) {
      let s = 0;
      for (let i = k; i < m; i++) s += v[i] * R[i * n + j];
      s = (2 * s) / vv;
      for (let i = k; i < m; i++) R[i * n + j] -= s * v[i];
    }
    for (let t = 0; t < T; t++) {
      let s = 0;
      for (let i = k; i < m; i++) s += v[i] * B[i * T + t];
      s = (2 * s) / vv;
      for (let i = k; i < m; i++) B[i * T + t] -= s * v[i];
    }
    diag[k] = R[k * n + k];
    maxDiag = Math.max(maxDiag, Math.abs(diag[k]));
  }
  // Back substitution; drop directions with negligible diagonal (collinear columns).
  const X = new Float64Array(n * T);
  let rank = 0;
  const keep = new Uint8Array(n);
  for (let k = 0; k < n; k++)
    if (Math.abs(diag[k]) > 1e-10 * maxDiag) {
      keep[k] = 1;
      rank++;
    }
  for (let t = 0; t < T; t++)
    for (let k = n - 1; k >= 0; k--) {
      if (!keep[k]) continue;
      let s = B[k * T + t];
      for (let j = k + 1; j < n; j++) s -= R[k * n + j] * X[j * T + t];
      X[k * T + t] = s / R[k * n + k];
    }
  let rss = 0;
  for (let t = 0; t < T; t++) {
    for (let k = 0; k < n; k++) if (!keep[k]) rss += B[k * T + t] ** 2;
    for (let i = n; i < m; i++) rss += B[i * T + t] ** 2;
  }
  return { X, rss, rank };
}

/** Data as a row-major nChan × nT matrix from per-channel arrays (or a single map). */
export function toMatrix(data: ArrayLike<number>[] | ArrayLike<number>): { Y: Float64Array; nChan: number; nT: number } {
  if (typeof (data as ArrayLike<number>[])[0] === 'number') {
    const y = data as ArrayLike<number>;
    return { Y: Float64Array.from(y), nChan: y.length, nT: 1 };
  }
  const rows = data as ArrayLike<number>[];
  const nChan = rows.length;
  const nT = rows[0].length;
  const Y = new Float64Array(nChan * nT);
  for (let c = 0; c < nChan; c++) for (let t = 0; t < nT; t++) Y[c * nT + t] = rows[c][t];
  return { Y, nChan, nT };
}

export function sumSq(Y: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < Y.length; i++) s += Y[i] * Y[i];
  return s;
}

/** Stack several nChan × 3 leadfields side by side (nChan × 3k). */
export function stackColumns(cols: Float64Array[], nChan: number): Float64Array {
  const k = cols.length;
  const A = new Float64Array(nChan * 3 * k);
  for (let c = 0; c < nChan; c++) for (let i = 0; i < k; i++) for (let o = 0; o < 3; o++) A[c * 3 * k + 3 * i + o] = cols[i][c * 3 + o];
  return A;
}

export interface DipoleFit {
  /** Positions (m), one per dipole. */
  pos: Vec3[];
  /** Moments per dipole: 3 × nT (row-major [axis][t]) in nA·m (rotating dipoles). */
  moments: Float64Array[];
  gof: number;
  rss: number;
}

/** Fit rotating dipoles at given leadfields (each nChan × 3) to Y (nChan × nT). */
export function fitAt(cols: Float64Array[], Y: Float64Array, nChan: number, nT: number, norm = sumSq(Y)): { moments: Float64Array[]; gof: number; rss: number } {
  const A = stackColumns(cols, nChan);
  const { X, rss } = lstsq(A, nChan, 3 * cols.length, Y, nT);
  const moments = cols.map((_, i) => X.slice(3 * i * nT, 3 * (i + 1) * nT));
  return { moments, gof: 1 - rss / norm, rss };
}

/** GOF of a single rotating dipole at every grid point (or at the given points). */
export function scanSingle(vol: VolumeLeadfield, Y: Float64Array, nT: number, points?: ArrayLike<number>): Float64Array {
  const n = points ? points.length : vol.nPts;
  const out = new Float64Array(n);
  const norm = sumSq(Y);
  for (let i = 0; i < n; i++) {
    const p = points ? points[i] : i;
    out[i] = fitAt([gridColumns(vol, p)], Y, vol.nChan, nT, norm).gof;
  }
  return out;
}

/** GOF of a dipole at every grid point, given fixed other dipoles (leadfields `fixed`). */
export function scanGiven(vol: VolumeLeadfield, Y: Float64Array, nT: number, fixed: Float64Array[]): Float64Array {
  const out = new Float64Array(vol.nPts);
  const norm = sumSq(Y);
  for (let p = 0; p < vol.nPts; p++) out[p] = fitAt([...fixed, gridColumns(vol, p)], Y, vol.nChan, nT, norm).gof;
  return out;
}

export function argmax(a: ArrayLike<number>): number {
  let b = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i;
  return b;
}

/** Nelder–Mead minimisation (standard coefficients). */
export function nelderMead(f: (x: Float64Array) => number, x0: ArrayLike<number>, opts: { step?: number | number[]; maxIter?: number; tolX?: number; tolF?: number } = {}): { x: Float64Array; f: number; iterations: number } {
  const n = x0.length;
  const steps = Array.isArray(opts.step) ? opts.step : Array(n).fill(opts.step ?? 0.005);
  const maxIter = opts.maxIter ?? 400;
  const tolX = opts.tolX ?? 1e-5;
  const tolF = opts.tolF ?? 1e-9;
  const pts: Float64Array[] = [Float64Array.from(x0)];
  for (let i = 0; i < n; i++) {
    const p = Float64Array.from(x0);
    p[i] += steps[i];
    pts.push(p);
  }
  let fs = pts.map(f);
  let it = 0;
  for (; it < maxIter; it++) {
    const order = fs.map((_, i) => i).sort((a, b) => fs[a] - fs[b]);
    const P = order.map((i) => pts[i]);
    const F = order.map((i) => fs[i]);
    pts.splice(0, pts.length, ...P);
    fs = F;
    let spread = 0;
    for (let i = 1; i <= n; i++) for (let k = 0; k < n; k++) spread = Math.max(spread, Math.abs(pts[i][k] - pts[0][k]));
    if (spread < tolX && Math.abs(fs[n] - fs[0]) < tolF) break;
    const c = new Float64Array(n);
    for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) c[k] += pts[i][k] / n;
    const at = (t: number) => c.map((ck, k) => ck + t * (pts[n][k] - ck));
    const xr = at(-1);
    const fr = f(xr);
    if (fr < fs[0]) {
      const xe = at(-2);
      const fe = f(xe);
      if (fe < fr) {
        pts[n] = xe;
        fs[n] = fe;
      } else {
        pts[n] = xr;
        fs[n] = fr;
      }
    } else if (fr < fs[n - 1]) {
      pts[n] = xr;
      fs[n] = fr;
    } else {
      const outside = fr < fs[n];
      const xc = at(outside ? -0.5 : 0.5);
      const fc = f(xc);
      if (fc < (outside ? fr : fs[n])) {
        pts[n] = xc;
        fs[n] = fc;
      } else {
        for (let i = 1; i <= n; i++) {
          pts[i] = pts[i].map((v, k) => pts[0][k] + 0.5 * (v - pts[0][k]));
          fs[i] = f(pts[i]);
        }
      }
    }
  }
  const b = argmax(fs.map((v) => -v));
  return { x: pts[b], f: fs[b], iterations: it };
}

/**
 * Refine k rotating dipoles from starting positions by Nelder–Mead on the interpolated leadfield.
 * Positions where the leadfield cannot be interpolated (outside the grid) get a large cost.
 */
export function refine(vol: VolumeLeadfield, Y: Float64Array, nT: number, start: Vec3[], opts: { step?: number; maxIter?: number } = {}): DipoleFit {
  const norm = sumSq(Y);
  const k = start.length;
  const cost = (x: Float64Array) => {
    const cols: Float64Array[] = [];
    for (let i = 0; i < k; i++) {
      const c = interpColumns(vol, [x[3 * i], x[3 * i + 1], x[3 * i + 2]]);
      if (!c) return 10;
      cols.push(c);
    }
    return fitAt(cols, Y, vol.nChan, nT, norm).rss / norm;
  };
  const x0 = new Float64Array(3 * k);
  start.forEach((p, i) => x0.set(p, 3 * i));
  const res = nelderMead(cost, x0, { step: opts.step ?? 0.004, maxIter: opts.maxIter ?? 150 * k, tolX: 2e-5, tolF: 1e-10 });
  const pos: Vec3[] = Array.from({ length: k }, (_, i) => [res.x[3 * i], res.x[3 * i + 1], res.x[3 * i + 2]] as Vec3);
  const cols = pos.map((p) => interpColumns(vol, p));
  if (cols.some((c) => !c)) {
    // Every simplex vertex left the grid (cannot happen from a valid start); return the start.
    const c0 = start.map((p) => interpColumns(vol, p) ?? new Float64Array(vol.nChan * 3));
    const f0 = fitAt(c0, Y, vol.nChan, nT, norm);
    return { pos: start.map((p) => [...p] as Vec3), moments: f0.moments, gof: f0.gof, rss: f0.rss };
  }
  const fit = fitAt(cols as Float64Array[], Y, vol.nChan, nT, norm);
  return { pos, moments: fit.moments, gof: fit.gof, rss: fit.rss };
}

const gridPos = (vol: VolumeLeadfield, p: number): Vec3 => [vol.pos[3 * p], vol.pos[3 * p + 1], vol.pos[3 * p + 2]];

/** One rotating dipole: grid scan, then simplex refinement from the best grid point. */
export function fitSingle(vol: VolumeLeadfield, Y: Float64Array, nT: number, opts: { refine?: boolean } = {}): DipoleFit & { scan: Float64Array; best: number } {
  const scan = scanSingle(vol, Y, nT);
  const best = argmax(scan);
  if (opts.refine === false) {
    const f = fitAt([gridColumns(vol, best)], Y, vol.nChan, nT);
    return { pos: [gridPos(vol, best)], moments: f.moments, gof: f.gof, rss: f.rss, scan, best };
  }
  const r = refine(vol, Y, nT, [gridPos(vol, best)]);
  // The simplex can only improve on the grid point; keep the grid point if it somehow did not.
  if (r.gof < scan[best]) {
    const f = fitAt([gridColumns(vol, best)], Y, vol.nChan, nT);
    return { pos: [gridPos(vol, best)], moments: f.moments, gof: f.gof, rss: f.rss, scan, best };
  }
  return { ...r, scan, best };
}

/**
 * k rotating dipoles by alternating grid scans (each dipole re-scanned with the others fixed, until
 * no change), then a joint simplex refinement. `start` gives initial grid points (default: greedy,
 * each new dipole scanned given the previous ones).
 */
export function fitMulti(vol: VolumeLeadfield, Y: Float64Array, nT: number, k: number, opts: { start?: number[]; refine?: boolean; maxSweeps?: number } = {}): DipoleFit & { grid: number[] } {
  let pts: number[] = [];
  if (opts.start) pts = opts.start.slice(0, k);
  while (pts.length < k) {
    const s = scanGiven(vol, Y, nT, pts.map((p) => gridColumns(vol, p)));
    pts.forEach((p) => (s[p] = -Infinity));
    pts.push(argmax(s));
  }
  for (let sweep = 0; sweep < (opts.maxSweeps ?? 6); sweep++) {
    let changed = false;
    for (let i = 0; i < k; i++) {
      const others = pts.filter((_, j) => j !== i);
      const s = scanGiven(vol, Y, nT, others.map((p) => gridColumns(vol, p)));
      others.forEach((p) => (s[p] = -Infinity));
      const b = argmax(s);
      if (b !== pts[i]) {
        pts[i] = b;
        changed = true;
      }
    }
    if (!changed) break;
  }
  const norm = sumSq(Y);
  const gridFit = fitAt(pts.map((p) => gridColumns(vol, p)), Y, vol.nChan, nT, norm);
  if (opts.refine === false) return { pos: pts.map((p) => gridPos(vol, p)), moments: gridFit.moments, gof: gridFit.gof, rss: gridFit.rss, grid: pts };
  const r = refine(vol, Y, nT, pts.map((p) => gridPos(vol, p)));
  if (r.gof < gridFit.gof) return { pos: pts.map((p) => gridPos(vol, p)), moments: gridFit.moments, gof: gridFit.gof, rss: gridFit.rss, grid: pts };
  return { ...r, grid: pts };
}

/** Pairs of grid points mirrored across the midline (left point first, |x| ≥ minX). */
export function symmetricPairs(vol: VolumeLeadfield, minX = 0.005): [number, number][] {
  const out: [number, number][] = [];
  for (let p = 0; p < vol.nPts; p++) {
    if (vol.pos[3 * p] > -minX) continue;
    const q = mirrorPoint(vol, p);
    if (q >= 0) out.push([p, q]);
  }
  return out;
}

/** Best mirror-symmetric pair of rotating dipoles on the grid (positions symmetric, moments free). */
export function scanSymmetric(vol: VolumeLeadfield, Y: Float64Array, nT: number): { pairs: [number, number][]; gof: Float64Array; best: number } {
  const pairs = symmetricPairs(vol);
  const norm = sumSq(Y);
  const gof = new Float64Array(pairs.length);
  pairs.forEach(([a, b], i) => (gof[i] = fitAt([gridColumns(vol, a), gridColumns(vol, b)], Y, vol.nChan, nT, norm).gof));
  return { pairs, gof, best: argmax(gof) };
}

/** Random-start two-dipole fits: each start is a random pair of grid points, refined by the simplex.
 * Shows that the cost function has several local minima. */
export function multiStart(vol: VolumeLeadfield, Y: Float64Array, nT: number, k: number, nStarts: number, seed = 1): DipoleFit[] {
  const r = rng(seed);
  const out: DipoleFit[] = [];
  for (let s = 0; s < nStarts; s++) {
    const start: Vec3[] = [];
    for (let i = 0; i < k; i++) start.push(gridPos(vol, Math.floor(r() * vol.nPts)));
    out.push(refine(vol, Y, nT, start, { step: 0.01, maxIter: 200 * k }));
  }
  return out;
}

/** Euclidean distance (m). */
export function dist(a: ArrayLike<number>, b: ArrayLike<number>): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

/** Moment magnitude (nA·m) of a fitted dipole at time t. */
export function momentNorm(m: Float64Array, nT: number, t = 0): number {
  return Math.hypot(m[t], m[nT + t], m[2 * nT + t]);
}

/** Direction of a fitted moment at time t (unit vector). */
export function momentDir(m: Float64Array, nT: number, t = 0): Vec3 {
  const n = momentNorm(m, nT, t) || 1;
  return [m[t] / n, m[nT + t] / n, m[2 * nT + t] / n];
}
