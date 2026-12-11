/**
 * The surface Laplacian (current source density, CSD) on the toy head of the "The inverse problem"
 * page: radial dipoles at any depth in MNE's four-shell sphere, electrodes evenly spaced on the scalp
 * arc from −80° to 80°, potentials in µV relative to infinity. The CSD is minus the second derivative
 * of the potential along the arc, by finite differences between neighbouring electrodes (the
 * nearest-neighbour Laplacian of Hjorth, 1975, in one dimension): a constant added to every electrode,
 * which is all a change of reference does, cancels. The true surface Laplacian also sums the second
 * derivative across the arc; on this one-dimensional slice only the along-arc term is shown.
 * Reference values: data/scripts/make_csd_toy_fixtures.py.
 */
import { FOUR_SHELL, spherePotential, type Vec3 } from './sphereEEG';
import { SCALP_RADIUS, electrodeDeg } from './toyInverse';

export type RefKind = 'infinity' | 'average' | 'left';

export interface RadialSource {
  /** Angle from the vertex, degrees (negative = left). */
  deg: number;
  /** Depth below the scalp, m. */
  depth: number;
  /** Dipole moment, nA·m (positive = pointing out of the head). */
  amp: number;
}

const rad = (d: number) => (d * Math.PI) / 180;

/** Points on the scalp arc at the given angles. */
export const scalpPoints = (deg: number[]): Vec3[] => deg.map((d) => [SCALP_RADIUS * Math.sin(rad(d)), 0, SCALP_RADIUS * Math.cos(rad(d))]);

/** Potential (µV, relative to infinity) at scalp points at the given angles. */
export function potentialAt(deg: number[], sources: RadialSource[]): Float64Array {
  const pts = scalpPoints(deg);
  const out = new Float64Array(deg.length);
  for (const s of sources) {
    const r = SCALP_RADIUS - s.depth;
    const u: Vec3 = [Math.sin(rad(s.deg)), 0, Math.cos(rad(s.deg))];
    const v = spherePotential([u[0] * r, 0, u[2] * r], [u[0] * s.amp * 1e-9, 0, u[2] * s.amp * 1e-9], pts, FOUR_SHELL);
    for (let i = 0; i < deg.length; i++) out[i] += v[i] * 1e6;
  }
  return out;
}

/** Electrode potentials (µV, relative to infinity) for nElec electrodes. */
export const electrodePotentials = (nElec: number, sources: RadialSource[]) => potentialAt(electrodeDeg(nElec), sources);

/** The value subtracted from every electrode by a reference. */
export function referenceOffset(v: ArrayLike<number>, kind: RefKind): number {
  if (kind === 'infinity') return 0;
  if (kind === 'left') return v[0];
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i];
  return s / v.length;
}

export function rereference(v: ArrayLike<number>, kind: RefKind): Float64Array {
  const c = referenceOffset(v, kind);
  return Float64Array.from(v, (x) => x - c);
}

/** Distance between neighbouring electrodes along the scalp, cm. */
export const electrodeSpacingCm = (nElec: number) => (rad(160) * SCALP_RADIUS * 100) / (nElec - 1);

/**
 * CSD in µV/cm² at each electrode: −(v[i−1] − 2 v[i] + v[i+1]) / h², with h the spacing in cm.
 * The two edge electrodes have only one neighbour and get NaN.
 */
export function laplacian(v: ArrayLike<number>, hCm: number): Float64Array {
  const n = v.length;
  const out = new Float64Array(n).fill(NaN);
  for (let i = 1; i < n - 1; i++) out[i] = -(v[i - 1] - 2 * v[i] + v[i + 1]) / (hCm * hCm);
  return out;
}

/**
 * How well a profile separates two sources on either side of the midpoint m: the fall from the smaller
 * of the two peaks (the largest value on each side of m) to the lowest value between the two peaks, as
 * a fraction of that peak. 0: one merged peak; 1: the profile falls to zero between them; above 1: it
 * changes sign. NaN values (edge electrodes) are skipped.
 */
export function dipBetween(x: ArrayLike<number>, y: ArrayLike<number>, mid: number): number {
  let iL = -1;
  let iR = -1;
  for (let i = 0; i < x.length; i++) {
    if (!Number.isFinite(y[i])) continue;
    if (x[i] <= mid) {
      if (iL < 0 || y[i] > y[iL]) iL = i;
    } else if (iR < 0 || y[i] > y[iR]) iR = i;
  }
  if (iL < 0 || iR < 0) return NaN;
  const peak = Math.min(y[iL], y[iR]);
  if (!(peak > 0)) return NaN;
  let low = Infinity;
  for (let i = iL; i <= iR; i++) if (Number.isFinite(y[i])) low = Math.min(low, y[i]);
  return (peak - low) / peak;
}

/** Full width at half maximum (cm) of the main positive peak of a densely sampled profile. */
export function fwhm(x: ArrayLike<number>, y: ArrayLike<number>): number {
  let k = 0;
  for (let i = 1; i < y.length; i++) if (y[i] > y[k]) k = i;
  const half = y[k] / 2;
  const cross = (i: number, j: number) => x[i] + ((half - y[i]) / (y[j] - y[i])) * (x[j] - x[i]);
  let lo = k;
  while (lo > 0 && y[lo - 1] > half) lo--;
  let hi = k;
  while (hi < y.length - 1 && y[hi + 1] > half) hi++;
  if (lo === 0 || hi === y.length - 1) return NaN;
  return cross(hi, hi + 1) - cross(lo - 1, lo);
}
