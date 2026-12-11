/**
 * Source-space spacing on fsaverage (public/data/src_spacing.*, made by
 * data/scripts/make_source_options_data.py): the left-hemisphere ico-5 white and inflated
 * surfaces and the source points of oct4 … ico5, plus small helpers for the spacing demos
 * of the source-space page (view rotation, painter's ordering, localization metrics against a
 * position that need not be in the source space).
 */

export const SPACING_NAMES = ['oct4', 'ico3', 'oct5', 'ico4', 'oct6', 'ico5'] as const;
export type SpacingName = (typeof SPACING_NAMES)[number];

/** fsaverage numbers (both hemispheres; white surface 1,304 cm²), from make_source_options_data.py table. */
export const SPACING_TABLE: Record<SpacingName, { total: number; edgeMm: number; areaMm2: number }> = {
  oct4: { total: 516, edgeMm: 15.4, areaMm2: 253 },
  ico3: { total: 1284, edgeMm: 10.4, areaMm2: 102 },
  oct5: { total: 2052, edgeMm: 8.56, areaMm2: 63.6 },
  ico4: { total: 5124, edgeMm: 5.55, areaMm2: 25.5 },
  oct6: { total: 8196, edgeMm: 4.49, areaMm2: 15.9 },
  ico5: { total: 20484, edgeMm: 2.85, areaMm2: 6.37 },
};

export interface SpacingSet {
  name: SpacingName;
  n: number;
  /** Positions in mm, centred like the surfaces (n × 3). */
  white: Float32Array;
  inflated: Float32Array;
}

export interface SpacingData {
  nVertices: number;
  nTris: number;
  white: Float32Array;
  inflated: Float32Array;
  tris: Uint16Array;
  /** FreeSurfer sulcal depth in mm (positive in sulci). */
  sulc: Float32Array;
  sets: SpacingSet[];
}

interface BlockMeta {
  name: string;
  dtype: string;
  offset: number;
  length: number;
}

/** Decode the JSON + binary pair: int16 blocks are 0.1 mm, int8 sulc is 0.1 mm. */
export function decodeSpacing(meta: { nVertices: number; nTris: number; spacings: { name: string; n: number }[]; blocks: BlockMeta[] }, buf: ArrayBuffer): SpacingData {
  const get = (name: string): Float32Array | Uint16Array => {
    const b = meta.blocks.find((x) => x.name === name);
    if (!b) throw new Error(`src_spacing: missing block ${name}`);
    if (b.dtype === 'uint16') return new Uint16Array(buf, b.offset, b.length);
    const raw = b.dtype === 'int16' ? new Int16Array(buf, b.offset, b.length) : new Int8Array(buf, b.offset, b.length);
    return Float32Array.from(raw, (v) => v / 10);
  };
  const sets = meta.spacings.map((s) => ({
    name: s.name as SpacingName,
    n: s.n,
    white: get(`${s.name}_white`) as Float32Array,
    inflated: get(`${s.name}_inflated`) as Float32Array,
  }));
  return {
    nVertices: meta.nVertices,
    nTris: meta.nTris,
    white: get('white') as Float32Array,
    inflated: get('inflated') as Float32Array,
    tris: get('tris') as Uint16Array,
    sulc: get('sulc') as Float32Array,
    sets,
  };
}

let spacingP: Promise<SpacingData> | null = null;
export function loadSpacingData(): Promise<SpacingData> {
  if (!spacingP) {
    const base = import.meta.env.BASE_URL.replace(/\/$/, '');
    spacingP = Promise.all([fetch(`${base}/data/src_spacing.json`), fetch(`${base}/data/src_spacing.bin`)])
      .then(async ([m, b]) => {
        if (!m.ok || !b.ok) throw new Error(`HTTP ${m.ok ? b.status : m.status}`);
        return decodeSpacing(await m.json(), await b.arrayBuffer());
      })
      .catch((e) => {
        spacingP = null;
        throw e;
      });
  }
  return spacingP;
}

/**
 * Camera rotation (3 × 3, row-major) for a viewer in direction (azimuth, elevation) in degrees,
 * in MRI coordinates (+x right, +y anterior, +z superior): azimuth 0 = from the right (+x),
 * 90 = from the front, 180 = from the left. Rows: screen right, screen up, towards the viewer.
 */
export function viewRotation(azDeg: number, elDeg: number): number[] {
  const el = Math.max(-89.9, Math.min(89.9, elDeg)) * (Math.PI / 180);
  const az = azDeg * (Math.PI / 180);
  const d = [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)];
  const L = [-d[0], -d[1], -d[2]];
  // right = L × z
  let r = [L[1], -L[0], 0];
  const nr = Math.hypot(r[0], r[1]) || 1;
  r = [r[0] / nr, r[1] / nr, 0];
  // up = right × L
  const u = [r[1] * L[2] - r[2] * L[1], r[2] * L[0] - r[0] * L[2], r[0] * L[1] - r[1] * L[0]];
  return [...r, ...u, ...d];
}

export const VIEW_PRESETS: Record<string, [number, number]> = {
  Lateral: [180, 0],
  Medial: [0, 0],
  Top: [-90, 89.9],
  Bottom: [90, -89.9],
  Front: [90, 0],
  Back: [-90, 0],
};

/** Apply a viewRotation matrix to n × 3 positions: returns n × 3 (screen x, screen y, depth). */
export function rotatePoints(R: number[], p: ArrayLike<number>): Float32Array {
  const n = p.length / 3;
  const out = new Float32Array(p.length);
  for (let i = 0; i < n; i++) {
    const x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
    out[3 * i] = R[0] * x + R[1] * y + R[2] * z;
    out[3 * i + 1] = R[3] * x + R[4] * y + R[5] * z;
    out[3 * i + 2] = R[6] * x + R[7] * y + R[8] * z;
  }
  return out;
}

/**
 * Painter's order of front-facing triangles and points: items sorted far to near. Triangles are
 * coded as their index t ≥ 0, points as −(i + 1). Points are brought `bias` mm towards the viewer
 * so that a point on the surface is drawn after the triangles that contain it.
 */
export function paintOrder(rv: Float32Array, tris: ArrayLike<number>, rp: Float32Array | null, bias = 0.8): { order: Int32Array; shade: Float32Array } {
  const nt = tris.length / 3;
  const shade = new Float32Array(nt);
  const items: number[] = [];
  const depth: number[] = [];
  for (let t = 0; t < nt; t++) {
    const a = tris[3 * t], b = tris[3 * t + 1], c = tris[3 * t + 2];
    const ux = rv[3 * b] - rv[3 * a], uy = rv[3 * b + 1] - rv[3 * a + 1], uz = rv[3 * b + 2] - rv[3 * a + 2];
    const vx = rv[3 * c] - rv[3 * a], vy = rv[3 * c + 1] - rv[3 * a + 1], vz = rv[3 * c + 2] - rv[3 * a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1;
    if (nz <= 0) continue; // back-facing (FreeSurfer triangles are counter-clockwise seen from outside)
    shade[t] = nz / len;
    items.push(t);
    depth.push((rv[3 * a + 2] + rv[3 * b + 2] + rv[3 * c + 2]) / 3);
  }
  if (rp) {
    for (let i = 0; i < rp.length / 3; i++) {
      items.push(-(i + 1));
      depth.push(rp[3 * i + 2] + bias);
    }
  }
  const idx = Array.from(items.keys()).sort((i, j) => depth[i] - depth[j]);
  return { order: Int32Array.from(idx, (i) => items[i]), shade };
}

function argmaxAbs(f: ArrayLike<number>): number {
  let best = -1, bi = 0;
  for (let i = 0; i < f.length; i++) {
    const a = Math.abs(f[i]);
    if (a > best) {
      best = a;
      bi = i;
    }
  }
  return bi;
}

/** Distance (same unit as pos) from p to the source with the largest |f|. */
export function peakErrorTo(f: ArrayLike<number>, pos: ArrayLike<number>, p: ArrayLike<number>): number {
  const k = argmaxAbs(f);
  return Math.hypot(pos[3 * k] - p[0], pos[3 * k + 1] - p[1], pos[3 * k + 2] - p[2]);
}

/** Spatial dispersion around p: sqrt(Σ f_i² d_i² / Σ f_i²), as resolution analyses define it. */
export function dispersionTo(f: ArrayLike<number>, pos: ArrayLike<number>, p: ArrayLike<number>): number {
  let num = 0, den = 0;
  for (let i = 0; i < f.length; i++) {
    const w = f[i] * f[i];
    num += w * ((pos[3 * i] - p[0]) ** 2 + (pos[3 * i + 1] - p[1]) ** 2 + (pos[3 * i + 2] - p[2]) ** 2);
    den += w;
  }
  return den > 0 ? Math.sqrt(num / den) : 0;
}

/** Distance from p to the nearest of the positions (n × 3). */
export function nearestDistance(pos: ArrayLike<number>, p: ArrayLike<number>): number {
  let best = Infinity;
  for (let i = 0; i < pos.length / 3; i++) best = Math.min(best, (pos[3 * i] - p[0]) ** 2 + (pos[3 * i + 1] - p[1]) ** 2 + (pos[3 * i + 2] - p[2]) ** 2);
  return Math.sqrt(best);
}

export function median(x: ArrayLike<number>): number {
  const s = Float64Array.from(x).sort();
  const n = s.length;
  return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : NaN;
}
