/**
 * Scalp maps for the "What EEG can and cannot see" demos: EEG potentials (4-shell sphere, average
 * reference over a 66-electrode cap) and MEG radial fields (magnetometers 2 cm above the scalp).
 */
import { FOUR_SHELL, HEAD_RADIUS, spherePotential, type BergParams, type Vec3 } from '../../../lib/dsp/sphereEEG';
import { sphereField } from '../../../lib/dsp/sphereMEG';
import { GRID, MAX_ANGLE, gridPoints } from './HeadMap';
import { MONTAGE64 } from './montage64';

export const MEG_RADIUS = 0.11;
export const ELEC_U: Vec3[] = MONTAGE64.map((e) => e.u);
const ELEC_POS: Vec3[] = ELEC_U.map((u) => u.map((c) => c * HEAD_RADIUS) as Vec3);
const MEG_POS: Vec3[] = ELEC_U.map((u) => u.map((c) => c * MEG_RADIUS) as Vec3);

let grid: { idx: number[]; u: Vec3[]; area: number[] } | null = null;
/** Map pixels inside the disk: their index, unit vector and area on the 9 cm scalp (m²). */
export function mapGrid() {
  if (grid) return grid;
  const pts = gridPoints();
  const idx: number[] = [];
  const u: Vec3[] = [];
  const area: number[] = [];
  const d = 2 / (GRID - 1);
  pts.forEach((p, i) => {
    if (!p) return;
    idx.push(i);
    u.push(p);
    const th = Math.acos(Math.max(-1, Math.min(1, p[2])));
    // Azimuthal equidistant projection: area on the sphere = plane area × (R·MAX_ANGLE)² × sin θ / θ.
    area.push(d * d * (HEAD_RADIUS * MAX_ANGLE) ** 2 * (th > 1e-9 ? Math.sin(th) / th : 1));
  });
  grid = { idx, u, area };
  return grid;
}

/** Fill a full GRID×GRID array (NaN outside the disk) from values at mapGrid() pixels. */
export function toImage(v: ArrayLike<number>): Float64Array {
  const g = mapGrid();
  const out = new Float64Array(GRID * GRID).fill(NaN);
  g.idx.forEach((i, k) => (out[i] = v[k]));
  return out;
}

/** EEG (V) at the electrodes and at the map pixels, average reference over the electrodes. */
export function eegMaps(pos: Vec3, q: Vec3, model: BergParams = FOUR_SHELL) {
  const g = mapGrid();
  const elec = spherePotential(pos, q, ELEC_POS, model);
  const mean = elec.reduce((a, b) => a + b, 0) / elec.length;
  const px = spherePotential(pos, q, g.u.map((u) => u.map((c) => c * HEAD_RADIUS) as Vec3), model);
  return { elec: elec.map((v) => v - mean), px: px.map((v) => v - mean) };
}

/** Radial MEG field (T) at sensors above the electrodes and at the map pixels. */
export function megMaps(pos: Vec3, q: Vec3) {
  const g = mapGrid();
  return {
    elec: sphereField(pos, q, MEG_POS, ELEC_U),
    px: sphereField(pos, q, g.u.map((u) => u.map((c) => c * MEG_RADIUS) as Vec3), g.u),
  };
}

export const maxAbs = (v: ArrayLike<number>) => {
  let m = 0;
  for (let i = 0; i < v.length; i++) m = Math.max(m, Math.abs(v[i]));
  return m;
};

/** Scalp area (cm², on the 9 cm sphere) where |v| is at least half its maximum. */
export function halfMaxArea(px: ArrayLike<number>): number {
  const g = mapGrid();
  const m = maxAbs(px);
  if (m === 0) return 0;
  let a = 0;
  for (let k = 0; k < px.length; k++) if (Math.abs(px[k]) >= m / 2) a += g.area[k];
  return a * 1e4;
}
