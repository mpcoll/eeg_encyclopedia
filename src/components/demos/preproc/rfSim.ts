/**
 * Simulations for the preprocessing/referencing and compare-references pages: dipoles in the four-shell
 * sphere (potentials relative to infinity, as in MNE), the 64-channel cap of the Neural origins page plus
 * the nasion as a 'nose' electrode, and every reference scheme as a matrix (src/lib/dsp/reference.ts).
 */
import { FOUR_SHELL, HEAD_RADIUS, HOMOGENEOUS, spherePotential, type BergParams, type Vec3 } from '../../../lib/dsp/sphereEEG';
import { csdMatrix, referenceMatrix, restMatrix, type Matrix } from '../../../lib/dsp/reference';
import { MONTAGE64 } from '../foundations/montage64';

/** Nasion direction in the frame of montage64 (data/scripts/make_referencing_fixtures.py). */
export const NOSE: Vec3 = [0.00453, 0.94143, -0.33717];

export const ALL_ELECTRODES: { name: string; u: Vec3 }[] = [...MONTAGE64.map((e) => ({ name: e.name, u: e.u as Vec3 })), { name: 'Nose', u: NOSE }];

const SET19 = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T7', 'C3', 'Cz', 'C4', 'T8', 'P7', 'P3', 'Pz', 'P4', 'P8', 'O1', 'O2'];
const SET32 = ['Fp1', 'AF3', 'F7', 'F3', 'FC1', 'FC5', 'T7', 'C3', 'CP1', 'CP5', 'P7', 'P3', 'Pz', 'PO3', 'O1', 'Oz', 'O2', 'PO4', 'P4', 'P8', 'CP6', 'CP2', 'C4', 'T8', 'FC6', 'FC2', 'F4', 'F8', 'AF4', 'Fp2', 'Fz', 'Cz'];
export type ChannelSet = '19' | '32' | '64';
export const SET_LABEL: Record<ChannelSet, string> = { '19': '19 (10-20)', '32': '32', '64': '64 + TP9/TP10' };

/**
 * Electrodes of a cap. The mastoid sites (TP9/TP10) and the nose are always recorded (as reference
 * candidates) but only the 64-channel cap includes the mastoids in the average.
 */
export function capElectrodes(set: ChannelSet): string[] {
  const scalp = set === '19' ? SET19 : set === '32' ? SET32 : MONTAGE64.map((e) => e.name);
  const extra = ['TP9', 'TP10', 'Nose'].filter((n) => !scalp.includes(n));
  return [...scalp, ...extra];
}

/** Channels that enter the average reference, REST and CSD: the scalp cap (without the nose, and without TP9/TP10 unless they are part of the cap). */
export function scalpOf(set: ChannelSet): string[] {
  return set === '19' ? SET19 : set === '32' ? SET32 : MONTAGE64.map((e) => e.name);
}

export function unitOf(name: string): Vec3 {
  const e = ALL_ELECTRODES.find((x) => x.name === name);
  if (!e) throw new Error(`unknown electrode ${name}`);
  return e.u;
}

export interface Dipole {
  pos: Vec3;
  /** Moment in A·m. */
  q: Vec3;
}

/** Potentials (µV, relative to infinity) at the named electrodes for a set of dipoles. */
export function potentials(dipoles: Dipole[], names: string[], model: BergParams = FOUR_SHELL): Float64Array {
  const el = names.map((n) => unitOf(n).map((v) => v * HEAD_RADIUS) as Vec3);
  const out = new Float64Array(names.length);
  for (const d of dipoles) {
    const v = spherePotential(d.pos, d.q, el, model);
    for (let i = 0; i < v.length; i++) out[i] += v[i] * 1e6;
  }
  return out;
}

/** A dipole at depth (m below the scalp) under direction u, with moment `nAm` (nA·m) along `ori` (normalized). */
export function dipoleUnder(u: Vec3, depth: number, ori: Vec3, nAm: number): Dipole {
  const r = Math.hypot(...u);
  const rr = (HEAD_RADIUS - depth) / r;
  const on = Math.hypot(...ori);
  return { pos: [u[0] * rr, u[1] * rr, u[2] * rr], q: ori.map((o) => (o / on) * nAm * 1e-9) as Vec3 };
}

export type Scenario = 'posterior' | 'temporal' | 'n170' | 'vertex';
export const SCENARIO_LABEL: Record<Scenario, string> = {
  posterior: 'Parietal, radial (P3-like)',
  temporal: 'Temporal, tangential (auditory N1)',
  n170: 'Occipito-temporal (N170)',
  vertex: 'Under the vertex',
};
/** Electrode where each scenario's component is usually measured. */
export const SCENARIO_TARGET: Record<Scenario, string> = { posterior: 'Pz', temporal: 'Cz', n170: 'P8', vertex: 'Cz' };

const norm = (v: Vec3): Vec3 => {
  const n = Math.hypot(...v);
  return [v[0] / n, v[1] / n, v[2] / n];
};

/**
 * Bilateral occipito-temporal dipoles (one per hemisphere) whose negative pole points to the lower
 * lateral occipito-temporal scalp and positive pole to the vertex and forehead: the N170/VPP configuration
 * described by Joyce & Rossion (2005). Moment per dipole in nA·m.
 */
export function n170Dipoles(nAm: number): Dipole[] {
  const out: Dipole[] = [];
  for (const s of [-1, 1]) {
    const pos: Vec3 = [s * 0.042, -0.05, 0.005];
    // positive end toward the vertex and front, slightly medial
    const ori = norm([-s * 0.25, 0.55, 0.8]);
    out.push({ pos, q: ori.map((o) => o * nAm * 1e-9) as Vec3 });
  }
  return out;
}

export function scenarioDipoles(s: Scenario): Dipole[] {
  switch (s) {
    case 'posterior':
      return [dipoleUnder(unitOf('Pz'), 0.025, unitOf('Pz'), 20)];
    case 'temporal': {
      // Superior temporal plane, current pointing down: negative at fronto-central sites, positive at the mastoids.
      return [-1, 1].map((sg) => ({ pos: [sg * 0.05, 0.005, 0.012] as Vec3, q: norm([sg * -0.25, 0.1, -1]).map((o) => o * 15e-9) as Vec3 }));
    }
    case 'n170':
      return n170Dipoles(12);
    case 'vertex':
      return [dipoleUnder(unitOf('Cz'), 0.02, unitOf('Cz'), 15)];
  }
}

/* ---------------- Reference schemes ---------------- */

export type Scheme = 'infinity' | 'cz' | 'mastoids' | 'nose' | 'average' | 'rest' | 'csd';
export const SCHEME_LABEL: Record<Scheme, string> = {
  infinity: 'Infinity (truth)',
  cz: 'Cz',
  mastoids: 'Linked mastoids',
  nose: 'Nose',
  average: 'Average',
  rest: 'REST',
  csd: 'CSD',
};

/**
 * Source grid for REST: points every `step` m (multiples of the step from the centre) at least 5 mm inside
 * the inner skull (8.1 cm), as mne.setup_volume_source_space(sphere=..., pos=15.0) does.
 */
export function sourceGrid(step = 0.015, radius = 0.076): Vec3[] {
  const pts: Vec3[] = [];
  const n = Math.floor(radius / step);
  for (let i = -n; i <= n; i++)
    for (let j = -n; j <= n; j++)
      for (let k = -n; k <= n; k++) {
        const p: Vec3 = [i * step, j * step, k * step];
        const r = Math.hypot(...p);
        if (r <= radius && r >= 0.01) pts.push(p); // MNE: mindist 5 mm, exclude 10 mm
      }
  return pts;
}

/** Lead field (channels × 3·sources, µV per nA·m) of a source grid. */
export function leadField(names: string[], grid: Vec3[], model: BergParams): Float64Array[] {
  const el = names.map((n) => unitOf(n).map((v) => v * HEAD_RADIUS) as Vec3);
  const G = names.map(() => new Float64Array(3 * grid.length));
  const axes: Vec3[] = [
    [1e-9, 0, 0],
    [0, 1e-9, 0],
    [0, 0, 1e-9],
  ];
  grid.forEach((p, s) => {
    axes.forEach((q, a) => {
      const v = spherePotential(p, q, el, model);
      for (let i = 0; i < names.length; i++) G[i][3 * s + a] = v[i] * 1e6;
    });
  });
  return G;
}

const restCache = new Map<string, Matrix>();
const csdCache = new Map<string, Matrix>();

/**
 * Transform from the potentials at `names` (relative to infinity) to the potentials under `scheme`, for
 * the channels `names`. Average, REST and CSD use only the channels in `scalp` (other channels, e.g. the
 * mastoids or nose when they are not part of the cap, are re-referenced to the same reference but do not
 * enter it). CSD rows are only defined for the scalp channels (others are 0).
 */
export function schemeMatrix(scheme: Scheme, names: string[], scalp: string[], restModel: 'right' | 'wrong' = 'right'): Matrix {
  const n = names.length;
  const idx = (nm: string) => names.indexOf(nm);
  const scalpIdx = scalp.map(idx).filter((i) => i >= 0);
  switch (scheme) {
    case 'infinity':
      return referenceMatrix(n, []);
    case 'cz':
      return referenceMatrix(n, [idx('Cz')]);
    case 'mastoids':
      return referenceMatrix(n, [idx('TP9'), idx('TP10')]);
    case 'nose':
      return referenceMatrix(n, [idx('Nose')]);
    case 'average':
      return referenceMatrix(n, scalpIdx);
    case 'rest': {
      const key = `${names.join(',')}|${scalp.join(',')}|${restModel}`;
      let M = restCache.get(key);
      if (!M) {
        const sub = scalpIdx.map((i) => names[i]);
        const R = restMatrix(leadField(sub, sourceGrid(), restModel === 'right' ? FOUR_SHELL : HOMOGENEOUS));
        // Embed: scalp channels get R applied to the scalp channels; the others are referenced to the
        // same estimated reference (old value minus the reference implied for the scalp channels).
        M = Array.from({ length: n }, () => new Float64Array(n));
        // reference implied by REST: old_s − new_s is the same for every scalp channel s (R = I − 1·w).
        const w = new Float64Array(scalpIdx.length);
        for (let j = 0; j < scalpIdx.length; j++) w[j] = (j === 0 ? 1 : 0) - R[0][j];
        for (let i = 0; i < n; i++) {
          M[i][i] += 1;
          for (let j = 0; j < scalpIdx.length; j++) M[i][scalpIdx[j]] -= w[j];
        }
        restCache.set(key, M);
      }
      return M;
    }
    case 'csd': {
      const key = `${names.join(',')}|${scalp.join(',')}`;
      let M = csdCache.get(key);
      if (!M) {
        const sub = scalpIdx.map((i) => unitOf(names[i]));
        const C = csdMatrix(sub, { radius: HEAD_RADIUS });
        M = Array.from({ length: n }, () => new Float64Array(n));
        scalpIdx.forEach((i, a) => scalpIdx.forEach((j, b) => (M![i][j] = C[a][b])));
        csdCache.set(key, M);
      }
      return M;
    }
  }
}

/** Relative error ‖v − truth‖ / ‖truth‖ over the given indices. */
export function relError(v: ArrayLike<number>, truth: ArrayLike<number>, idx: number[]): number {
  let num = 0;
  let den = 0;
  for (const i of idx) {
    num += (v[i] - truth[i]) ** 2;
    den += truth[i] ** 2;
  }
  return Math.sqrt(num / den);
}

export function pearsonIdx(a: ArrayLike<number>, b: ArrayLike<number>, idx: number[]): number {
  let ma = 0;
  let mb = 0;
  for (const i of idx) {
    ma += a[i];
    mb += b[i];
  }
  ma /= idx.length;
  mb /= idx.length;
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (const i of idx) {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) ** 2;
    sbb += (b[i] - mb) ** 2;
  }
  return sab / Math.sqrt(saa * sbb);
}

export { FOUR_SHELL, HOMOGENEOUS };

/* ---------------- Background activity (compare-references arena) ---------------- */

/** n directions spread evenly over the sphere (Fibonacci lattice), keeping those with z ≥ zMin. */
export function fibonacciDirections(n: number, zMin: number): Vec3[] {
  const out: Vec3[] = [];
  const ga = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const z = 1 - (2 * (i + 0.5)) / n;
    const r = Math.sqrt(1 - z * z);
    const th = ga * i;
    if (z >= zMin) out.push([r * Math.cos(th), r * Math.sin(th), z]);
  }
  return out;
}

/**
 * Background: independent, equally strong radial dipoles 1.5 cm below the scalp, spread over the upper
 * head (one every ~2.5 cm), each with a variance of 1 (nA·m)². Returns the lead field (µV per nA·m).
 */
export function backgroundLeadField(names: string[]): Float64Array[] {
  const dirs = fibonacciDirections(400, -0.35);
  const el = names.map((n) => unitOf(n).map((v) => v * HEAD_RADIUS) as Vec3);
  const L = names.map(() => new Float64Array(dirs.length));
  dirs.forEach((u, k) => {
    const d = dipoleUnder(u, 0.015, u, 1);
    const v = spherePotential(d.pos, d.q, el, FOUR_SHELL);
    for (let i = 0; i < names.length; i++) L[i][k] = v[i] * 1e6;
  });
  return L;
}

/** Covariance M (σ² L Lᵀ + s² I) Mᵀ. */
export function transformedCov(M: Matrix, L: Float64Array[], sigma2: number, sensor2: number): Float64Array[] {
  const n = M.length;
  const k = L[0].length;
  // ML = M · L
  const ML = M.map((r) => {
    const out = new Float64Array(k);
    for (let j = 0; j < n; j++) {
      const w = r[j];
      if (w === 0) continue;
      const Lj = L[j];
      for (let c = 0; c < k; c++) out[c] += w * Lj[c];
    }
    return out;
  });
  const C = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++)
    for (let j = i; j < n; j++) {
      let s = 0;
      for (let c = 0; c < k; c++) s += ML[i][c] * ML[j][c];
      s *= sigma2;
      let e = 0;
      for (let c = 0; c < n; c++) e += M[i][c] * M[j][c];
      s += sensor2 * e;
      C[i][j] = s;
      C[j][i] = s;
    }
  return C;
}
