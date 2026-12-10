/**
 * Loader for the volume source grid of the dipole-fitting page (data/scripts/make_dipole_music_data.py):
 * 1821 points on a 10 mm grid inside fsaverage's inner skull, with the free-orientation EEG leadfield
 * of the 86 10-10 electrodes from the same 3-layer BEM as src_lf_fixed / src_lf_free.
 *
 * fsaverage is part of FreeSurfer (Fischl et al., 1999), redistributed in modified form under the
 * FreeSurfer Software License (public/data/LICENSE-FreeSurfer.txt).
 *
 * Coordinates: metres, fsaverage MRI coordinates (+x right, +y anterior, +z superior).
 * Leadfield: µV per nA·m, reference-free as stored; pickVolumeMontage() re-references.
 */
import type { MontageName, SourceMesh } from './sourceModel';

export type Vec3 = [number, number, number];

interface VolMeta {
  channels: string[];
  n_points: number;
  grid: { origin: Vec3; spacing: number; shape: [number, number, number] };
  blocks: Record<string, { dtype: string; offset: number; shape: number[] }>;
}

export interface VolumeLeadfield {
  channels: string[];
  nChan: number;
  nPts: number;
  /** nChan × (nPts·3), row-major; column 3p + k = point p, orientation k (x, y, z). */
  G: Float64Array;
  /** Grid point positions, nPts × 3 (m). */
  pos: Float32Array;
  /** Integer grid indices of each point, nPts × 3. */
  ijk: Int32Array;
  grid: { origin: Vec3; spacing: number; shape: [number, number, number] };
  /** Grid cell (i + nx (j + ny k)) -> point index, or −1 outside the inner skull. */
  lookup: Int32Array;
  reference: 'none' | 'average';
}

/** Decode src_vol_lf.{json,bin} (exported for tests). */
export function decodeVolume(meta: VolMeta, buf: ArrayBuffer): VolumeLeadfield {
  const B = meta.blocks;
  const nPts = meta.n_points;
  const nChan = meta.channels.length;
  const pos = new Float32Array(buf, B.pos.offset, nPts * 3);
  const ijk = new Int32Array(buf, B.ijk.offset, nPts * 3);
  const scale = new Float32Array(buf, B.scale.offset, nPts * 3);
  const q = new Int16Array(buf, B.G.offset, nChan * nPts * 3);
  const nCol = nPts * 3;
  const G = new Float64Array(nChan * nCol);
  for (let c = 0; c < nChan; c++) for (let j = 0; j < nCol; j++) G[c * nCol + j] = q[c * nCol + j] * scale[j];
  const [nx, ny, nz] = meta.grid.shape;
  const lookup = new Int32Array(nx * ny * nz).fill(-1);
  for (let p = 0; p < nPts; p++) lookup[ijk[3 * p] + nx * (ijk[3 * p + 1] + ny * ijk[3 * p + 2])] = p;
  return { channels: meta.channels, nChan, nPts, G, pos, ijk, grid: meta.grid, lookup, reference: 'none' };
}

let cache: Promise<VolumeLeadfield> | null = null;

export function loadVolumeLeadfield(): Promise<VolumeLeadfield> {
  if (!cache) {
    const base = import.meta.env.BASE_URL.replace(/\/$/, '');
    cache = Promise.all([fetch(`${base}/data/src_vol_lf.json`), fetch(`${base}/data/src_vol_lf.bin`)]).then(async ([m, b]) => {
      if (!m.ok || !b.ok) throw new Error(`Could not load src_vol_lf (${m.status}/${b.status})`);
      return decodeVolume(await m.json(), await b.arrayBuffer());
    });
    cache.catch(() => (cache = null));
  }
  return cache;
}

/** Rows for the given channels (case-insensitive), average-referenced over them by default. */
export function pickVolumeMontage(vol: VolumeLeadfield, montage: MontageName | string[], opts: { mesh?: SourceMesh; reference?: 'average' | 'none' } = {}): VolumeLeadfield {
  let names: string[];
  if (Array.isArray(montage)) names = montage;
  else {
    if (!opts.mesh) throw new Error('pickVolumeMontage: pass {mesh} to use a montage name');
    names = opts.mesh.montages[montage];
  }
  const low = vol.channels.map((c) => c.toLowerCase());
  const rows = names.map((n) => {
    const i = low.indexOf(n.toLowerCase());
    if (i < 0) throw new Error(`Unknown channel ${n}`);
    return i;
  });
  const nCol = vol.nPts * 3;
  const G = new Float64Array(rows.length * nCol);
  rows.forEach((r, i) => G.set(vol.G.subarray(r * nCol, (r + 1) * nCol), i * nCol));
  const ref = opts.reference ?? 'average';
  if (ref === 'average') {
    const n = rows.length;
    for (let j = 0; j < nCol; j++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += G[i * nCol + j];
      s /= n;
      for (let i = 0; i < n; i++) G[i * nCol + j] -= s;
    }
  }
  return { ...vol, channels: rows.map((r) => vol.channels[r]), nChan: rows.length, G, reference: ref };
}

/** The nChan × 3 leadfield of grid point p (row-major: [c][k]). */
export function gridColumns(vol: VolumeLeadfield, p: number): Float64Array {
  const out = new Float64Array(vol.nChan * 3);
  const nCol = vol.nPts * 3;
  for (let c = 0; c < vol.nChan; c++) for (let k = 0; k < 3; k++) out[c * 3 + k] = vol.G[c * nCol + 3 * p + k];
  return out;
}

/**
 * Leadfield (nChan × 3) at an arbitrary position by trilinear interpolation between the 8
 * surrounding grid points. Returns null if a corner with non-zero weight lies outside the grid
 * (i.e. the position is too close to, or beyond, the inner skull).
 */
export function interpColumns(vol: VolumeLeadfield, p: ArrayLike<number>, out?: Float64Array): Float64Array | null {
  const { origin, spacing, shape } = vol.grid;
  const [nx, ny, nz] = shape;
  const f = [(p[0] - origin[0]) / spacing, (p[1] - origin[1]) / spacing, (p[2] - origin[2]) / spacing];
  const i0 = f.map(Math.floor);
  const d = f.map((v, k) => v - i0[k]);
  // Snap positions within 1e-6 of a grid plane onto it, so that a grid point needs no neighbours.
  for (let k = 0; k < 3; k++) {
    if (d[k] < 1e-6) d[k] = 0;
    else if (d[k] > 1 - 1e-6) {
      i0[k] += 1;
      d[k] = 0;
    }
  }
  const res = out ?? new Float64Array(vol.nChan * 3);
  res.fill(0);
  const nCol = vol.nPts * 3;
  for (let corner = 0; corner < 8; corner++) {
    const a = corner & 1;
    const b = (corner >> 1) & 1;
    const c = (corner >> 2) & 1;
    const w = (a ? d[0] : 1 - d[0]) * (b ? d[1] : 1 - d[1]) * (c ? d[2] : 1 - d[2]);
    if (w < 1e-12) continue;
    const i = i0[0] + a;
    const j = i0[1] + b;
    const k = i0[2] + c;
    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return null;
    const pt = vol.lookup[i + nx * (j + ny * k)];
    if (pt < 0) return null;
    for (let ch = 0; ch < vol.nChan; ch++) {
      const base = ch * nCol + 3 * pt;
      res[ch * 3] += w * vol.G[base];
      res[ch * 3 + 1] += w * vol.G[base + 1];
      res[ch * 3 + 2] += w * vol.G[base + 2];
    }
  }
  return res;
}

export function pointPos(vol: VolumeLeadfield, p: number): Vec3 {
  return [vol.pos[3 * p], vol.pos[3 * p + 1], vol.pos[3 * p + 2]];
}

/** Index of the grid point nearest to a position. */
export function nearestGridPoint(vol: VolumeLeadfield, p: ArrayLike<number>): number {
  let best = 0;
  let bd = Infinity;
  for (let i = 0; i < vol.nPts; i++) {
    const d = (vol.pos[3 * i] - p[0]) ** 2 + (vol.pos[3 * i + 1] - p[1]) ** 2 + (vol.pos[3 * i + 2] - p[2]) ** 2;
    if (d < bd) {
      bd = d;
      best = i;
    }
  }
  return best;
}

/** Index of the grid point mirrored across the midline (x → −x), or −1. */
export function mirrorPoint(vol: VolumeLeadfield, p: number): number {
  const x = -vol.pos[3 * p];
  const { origin, spacing, shape } = vol.grid;
  const i = Math.round((x - origin[0]) / spacing);
  if (i < 0 || i >= shape[0] || Math.abs(origin[0] + i * spacing - x) > 1e-4) return -1;
  return vol.lookup[i + shape[0] * (vol.ijk[3 * p + 1] + shape[1] * vol.ijk[3 * p + 2])];
}
