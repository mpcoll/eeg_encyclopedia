/**
 * Topographic maps for the visualization page: an azimuthal equidistant projection of the scalp seen
 * from above, spherical-spline or nearest-electrode interpolation, three extents (between the
 * electrodes, out to the head outline, the whole box) and contour lines (marching squares).
 */
import { splineWeights } from '../../../lib/dsp/montageSampling';

export type Vec3 = [number, number, number];
export type Extent = 'local' | 'head' | 'box';
export type Interp = 'spline' | 'nearest';

/** Grid size (pixels per side). */
export const TOPO_N = 85;

/** Screen position of a direction, in units where 90° from the vertex is 1 (front = +y). */
export function projectU(u: Vec3): [number, number] {
  const r = Math.hypot(u[0], u[1], u[2]);
  const th = Math.acos(Math.max(-1, Math.min(1, u[2] / r)));
  const h = Math.hypot(u[0], u[1]);
  const rho = th / (Math.PI / 2);
  return h > 0 ? [(u[0] / h) * rho, (u[1] / h) * rho] : [0, 0];
}

/** Inverse of projectU (angles past 179° are clamped). */
export function unproject(x: number, y: number): Vec3 {
  const rho = Math.hypot(x, y);
  const th = Math.min(rho * (Math.PI / 2), (179 * Math.PI) / 180);
  const s = rho > 0 ? Math.sin(th) / rho : 0;
  return [x * s, y * s, Math.cos(th)];
}

export interface TopoLayout {
  /** Electrode screen positions (head-outline units). */
  pos: [number, number][];
  /** Radius of the drawn head outline (encloses every electrode). */
  head: number;
  /** Half-width of the square grid. */
  half: number;
  /** Screen coordinates of the grid pixel centres, row-major, top row = front. */
  gx: Float64Array;
  gy: Float64Array;
  /** Pixel masks for each extent. */
  mask: Record<Extent, Uint8Array>;
  /** Interpolation weights (rows = pixels) for each method. */
  weights: Record<Interp, Float64Array[]>;
  n: number;
}

function cross(o: [number, number], a: [number, number], b: [number, number]) {
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

/** Convex hull (Andrew's monotone chain), counter-clockwise. */
export function convexHull(pts: [number, number][]): [number, number][] {
  const p = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const lower: [number, number][] = [];
  for (const q of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop();
    lower.push(q);
  }
  const upper: [number, number][] = [];
  for (let i = p.length - 1; i >= 0; i--) {
    const q = p[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop();
    upper.push(q);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

/** Median distance from each electrode to its nearest neighbour (screen units). */
export function medianSpacing(pos: [number, number][]): number {
  const d = pos.map((p, i) => Math.min(...pos.filter((_, j) => j !== i).map((q) => Math.hypot(p[0] - q[0], p[1] - q[1]))));
  d.sort((a, b) => a - b);
  const m = d.length >> 1;
  return d.length % 2 ? d[m] : (d[m - 1] + d[m]) / 2;
}

/** Is (x, y) inside the hull pushed out by `margin` (signed distance to each edge)? */
function insideExpanded(hull: [number, number][], x: number, y: number, margin: number): boolean {
  let inside = true;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i];
    const b = hull[(i + 1) % hull.length];
    const ex = b[0] - a[0];
    const ey = b[1] - a[1];
    const len = Math.hypot(ex, ey);
    // Outward normal for a counter-clockwise hull: (ey, −ex) / len.
    const d = ((x - a[0]) * ey - (y - a[1]) * ex) / len;
    if (d > 0) inside = false;
  }
  if (inside) return true;
  // Outside: within `margin` of the polygon (distance to the nearest edge segment or vertex).
  let best = Infinity;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i];
    const b = hull[(i + 1) % hull.length];
    const ex = b[0] - a[0];
    const ey = b[1] - a[1];
    const t = Math.max(0, Math.min(1, ((x - a[0]) * ex + (y - a[1]) * ey) / (ex * ex + ey * ey)));
    best = Math.min(best, Math.hypot(x - a[0] - t * ex, y - a[1] - t * ey));
  }
  return best <= margin;
}

export function makeLayout(u: Vec3[], n = TOPO_N): TopoLayout {
  const pos = u.map(projectU);
  const head = Math.max(1, ...pos.map((p) => Math.hypot(p[0], p[1]) + 0.06));
  const half = head * 1.18;
  const gx = new Float64Array(n * n);
  const gy = new Float64Array(n * n);
  for (let iy = 0; iy < n; iy++)
    for (let ix = 0; ix < n; ix++) {
      gx[iy * n + ix] = -half + (2 * half * ix) / (n - 1);
      gy[iy * n + ix] = half - (2 * half * iy) / (n - 1);
    }
  const hull = convexHull(pos);
  const margin = medianSpacing(pos) * 0.5;
  const mask: Record<Extent, Uint8Array> = { local: new Uint8Array(n * n), head: new Uint8Array(n * n), box: new Uint8Array(n * n).fill(1) };
  for (let i = 0; i < n * n; i++) {
    mask.head[i] = Math.hypot(gx[i], gy[i]) <= head ? 1 : 0;
    mask.local[i] = insideExpanded(hull, gx[i], gy[i], margin) ? 1 : 0;
  }
  const targets = Array.from({ length: n * n }, (_, i) => unproject(gx[i], gy[i]));
  const spline = splineWeights(u, targets) as Float64Array[];
  const unit = u.map((v) => {
    const r = Math.hypot(...v);
    return [v[0] / r, v[1] / r, v[2] / r] as Vec3;
  });
  const nearest = targets.map((t) => {
    let best = -2;
    let k = 0;
    unit.forEach((e, j) => {
      const c = e[0] * t[0] + e[1] * t[1] + e[2] * t[2];
      if (c > best) {
        best = c;
        k = j;
      }
    });
    const w = new Float64Array(u.length);
    w[k] = 1;
    return w;
  });
  return { pos, head, half, gx, gy, mask, weights: { spline, nearest }, n };
}

/** Interpolated values on the grid (NaN outside the extent). */
export function topoGrid(layout: TopoLayout, values: ArrayLike<number>, interp: Interp, extent: Extent): Float64Array {
  const { n, weights, mask } = layout;
  const W = weights[interp];
  const out = new Float64Array(n * n);
  for (let i = 0; i < n * n; i++) {
    if (!mask[extent][i]) {
      out[i] = NaN;
      continue;
    }
    const w = W[i];
    let s = 0;
    for (let j = 0; j < w.length; j++) s += w[j] * values[j];
    out[i] = s;
  }
  return out;
}

/**
 * Contour segments at the given level (marching squares on the pixel grid). Returns segments in
 * pixel coordinates [x1, y1, x2, y2] (x = column, y = row). Cells with a NaN corner are skipped.
 */
export function contourSegments(grid: ArrayLike<number>, n: number, level: number): [number, number, number, number][] {
  const segs: [number, number, number, number][] = [];
  const v = (x: number, y: number) => grid[y * n + x];
  const lerp = (a: number, b: number) => (level - a) / (b - a);
  for (let y = 0; y < n - 1; y++)
    for (let x = 0; x < n - 1; x++) {
      const a = v(x, y);
      const b = v(x + 1, y);
      const c = v(x + 1, y + 1);
      const d = v(x, y + 1);
      if (!(Number.isFinite(a) && Number.isFinite(b) && Number.isFinite(c) && Number.isFinite(d))) continue;
      const idx = (a > level ? 8 : 0) | (b > level ? 4 : 0) | (c > level ? 2 : 0) | (d > level ? 1 : 0);
      if (idx === 0 || idx === 15) continue;
      const top: [number, number] = [x + lerp(a, b), y];
      const right: [number, number] = [x + 1, y + lerp(b, c)];
      const bottom: [number, number] = [x + lerp(d, c), y + 1];
      const left: [number, number] = [x, y + lerp(a, d)];
      const add = (p: [number, number], q: [number, number]) => segs.push([p[0], p[1], q[0], q[1]]);
      switch (idx) {
        case 1: case 14: add(left, bottom); break;
        case 2: case 13: add(bottom, right); break;
        case 3: case 12: add(left, right); break;
        case 4: case 11: add(top, right); break;
        case 6: case 9: add(top, bottom); break;
        case 7: case 8: add(left, top); break;
        case 5: add(left, top); add(bottom, right); break;
        case 10: add(top, right); add(left, bottom); break;
      }
    }
  return segs;
}

/** Population standard deviation across channels at each time (the global field power). */
export function gfp(data: ArrayLike<number>[]): Float64Array {
  const nC = data.length;
  const nT = data[0].length;
  const out = new Float64Array(nT);
  for (let t = 0; t < nT; t++) {
    let m = 0;
    for (let c = 0; c < nC; c++) m += data[c][t];
    m /= nC;
    let s = 0;
    for (let c = 0; c < nC; c++) s += (data[c][t] - m) ** 2;
    out[t] = Math.sqrt(s / nC);
  }
  return out;
}

/** Re-reference channels × times: subtract the mean of `refIdx` channels (all channels = average). */
export function rereference(data: ArrayLike<number>[], refIdx: number[]): Float64Array[] {
  const nT = data[0].length;
  const ref = new Float64Array(nT);
  for (const k of refIdx) for (let t = 0; t < nT; t++) ref[t] += data[k][t] / refIdx.length;
  return data.map((row) => Float64Array.from(row, (v, t) => v - ref[t]));
}

/** Mean of each channel over the samples whose time (s) lies in [t0, t1] (the nearest sample if none). */
export function windowMean(data: ArrayLike<number>[], times: ArrayLike<number>, t0: number, t1: number): Float64Array {
  const idx: number[] = [];
  for (let t = 0; t < times.length; t++) if (times[t] >= t0 - 1e-9 && times[t] <= t1 + 1e-9) idx.push(t);
  if (!idx.length) {
    let best = 0;
    for (let t = 1; t < times.length; t++) if (Math.abs(times[t] - (t0 + t1) / 2) < Math.abs(times[best] - (t0 + t1) / 2)) best = t;
    idx.push(best);
  }
  return Float64Array.from(data, (row) => idx.reduce((s, t) => s + row[t], 0) / idx.length);
}
