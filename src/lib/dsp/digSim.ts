/**
 * The two simulations of the Electrode digitization page, on the template head of
 * public/data/src_dig_head.json (86 template electrodes, fiducials and the fsaverage scalp, mm,
 * MNE head frame). The code panels repeat them in Python with mne.transforms.fit_matched_points.
 *
 * 1. fiducialSim: the ear points are digitized d mm away from where they were marked on the MRI
 *    (behind or below), the recording is coregistered with the fiducials alone or with iterative
 *    closest point, and every electrode moves by |T(p) − p| (the electrodes themselves were measured
 *    exactly; the MRI frame is the digitizer frame, so the right answer is no transform at all).
 * 2. checkSim: a digitization with a typical mistake, and three checks that find it.
 */
import { gaussian, rng } from './random';
import {
  applyT,
  dist,
  FID_ORDER,
  fitFiducials,
  fitMatched,
  icp,
  MNE_FID_WEIGHTS,
  NearestGrid,
  rotationAngleDeg,
  type Fiducials,
  type Similarity,
  type V3,
} from './digitization';

export interface DigHead {
  names: string[];
  pos: V3[];
  fiducials: Fiducials;
  scalp: V3[];
  face: number[];
  hsp: number[];
}

export type EarDir = 'back' | 'down';
export type FitMode = 'fid' | 'icp' | 'icpNoFid';

export interface FiducialParams {
  d: number;
  dir: EarDir;
  ears: 'both' | 'left';
  fit: FitMode;
  /** Add 40 head-shape points on the face. */
  face: boolean;
  hspNoise: number;
  seed: number;
}

export interface FiducialResult {
  T: Similarity;
  digFid: Fiducials;
  hsp: V3[];
  errors: number[];
  angle: number;
  shift: number;
  mean: number;
  max: number;
  worst: number;
}

/** Every 18th point of the face patch: 40 points on the forehead, nose and cheeks. */
export const faceIndices = (head: DigHead) => head.face.filter((_, i) => i % 18 === 0);

/**
 * Head-shape points: the 40 scalp points of the data file (and, with face, 40 face points), plus
 * N(0, noise²) per coordinate, drawn in that order.
 */
export function headShape(head: DigHead, noise: number, seed: number, face = false): V3[] {
  const g = gaussian(rng(seed));
  const idx = face ? [...head.hsp, ...faceIndices(head)] : head.hsp;
  return idx.map((i) => {
    const p = head.scalp[i];
    return [p[0] + noise * g(), p[1] + noise * g(), p[2] + noise * g()] as V3;
  });
}

export function fiducialSim(head: DigHead, grid: NearestGrid, p: FiducialParams): FiducialResult {
  const v: V3 = p.dir === 'back' ? [0, -p.d, 0] : [0, 0, -p.d];
  const add = (a: V3): V3 => [a[0] + v[0], a[1] + v[1], a[2] + v[2]];
  const f = head.fiducials;
  const digFid: Fiducials = { nasion: f.nasion, lpa: add(f.lpa), rpa: p.ears === 'both' ? add(f.rpa) : f.rpa };
  const hsp = headShape(head, p.hspNoise, p.seed, p.face);
  let T: Similarity;
  if (p.fit === 'fid') T = fitFiducials(digFid, f, MNE_FID_WEIGHTS);
  else
    T = icp({ fid: digFid, hsp }, { fid: f, surface: grid }, { nIter: 20, useFiducials: p.fit === 'icp' });
  const errors = head.pos.map((q) => dist(applyT(T, q), q));
  let worst = 0;
  errors.forEach((e, i) => {
    if (e > errors[worst]) worst = i;
  });
  return {
    T,
    digFid,
    hsp,
    errors,
    angle: rotationAngleDeg(T.R),
    shift: Math.hypot(...T.t),
    mean: errors.reduce((a, b) => a + b, 0) / errors.length,
    max: errors[worst],
    worst,
  };
}

// ---------------------------------------------------------------------------------------------
export type Scenario = 'clean' | 'skip' | 'double' | 'swap' | 'lifted' | 'moved';

export const SCENARIO_INFO: Record<Scenario, string> = {
  clean: 'A clean digitization',
  skip: 'C3 skipped: every later point gets the next label',
  double: 'FC1 recorded twice: every later point gets the previous label',
  swap: 'CP1 and CP2 cables swapped (labels exchanged)',
  lifted: 'F6 digitized with the stylus 15 mm off the electrode',
  moved: 'Head moved 6 mm and turned 4° after point 50',
};

/** Rotation about a unit axis by deg degrees (row-major), Rodrigues' formula. */
export function axisAngle(axis: V3, deg: number): Float64Array {
  const n = Math.hypot(...axis);
  const [x, y, z] = axis.map((a) => a / n);
  const th = (deg * Math.PI) / 180;
  const c = Math.cos(th);
  const s = Math.sin(th);
  const C = 1 - c;
  return Float64Array.from([
    c + x * x * C, x * y * C - z * s, x * z * C + y * s,
    y * x * C + z * s, c + y * y * C, y * z * C - x * s,
    z * x * C - y * s, z * y * C + x * s, c + z * z * C,
  ]);
}

/** The individual head: template positions stretched 5% left–right, 2% shorter vertically, 1 mm noise. */
export const HEAD_STRETCH: V3 = [1.05, 1.0, 0.98];
/** Digitizer frame: the head turned 30° about z and 10° about x, 300 mm from the transmitter. */
export const DIGITIZER: Similarity = { R: mul3(axisAngle([0, 0, 1], 30), axisAngle([1, 0, 0], 10)), t: [40, 300, -20], s: 1 };
export const MOVE_AFTER = 50;
export const MOVE: Similarity = { R: axisAngle([0, 0, 1], 4), t: [6, 0, 0], s: 1 };

function mul3(a: Float64Array, b: Float64Array): Float64Array {
  const R = new Float64Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) R[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j];
  return R;
}

export interface CheckParams {
  scenario: Scenario;
  threshold: number;
  seed: number;
}

export interface CheckResult {
  /** Digitized fiducials (LPA, nasion, RPA), digitizer frame. */
  fid: V3[];
  /** Digitized points in the digitizer frame, in recording order, with the label each was given (null: extra). */
  points: { label: string | null; pos: V3 }[];
  /** Fit of the labelled points onto the template (similarity, robust). */
  T: Similarity;
  /** Per template electrode: its labelled point mapped into the template frame (null if no point). */
  mapped: (V3 | null)[];
  residual: (number | null)[];
  scalpDist: (number | null)[];
  duplicates: [number, number, number][];
  flagged: { index: number; reason: string }[];
  nInliers: number;
  missing: string[];
  extra: number;
}

/** The individual's electrodes and fiducials (LPA, nasion, RPA), in the digitizer frame. */
export function individualHead(head: DigHead, seed: number): { electrodes: V3[]; fid: V3[] } {
  const g = gaussian(rng(seed));
  const one = (p: V3) => applyT(DIGITIZER, [p[0] * HEAD_STRETCH[0] + g(), p[1] * HEAD_STRETCH[1] + g(), p[2] * HEAD_STRETCH[2] + g()]);
  const electrodes = head.pos.map(one);
  const fid = FID_ORDER.map((k) => one(head.fiducials[k]));
  return { electrodes, fid };
}

export function recordPoints(head: DigHead, scenario: Scenario, seed: number): { fid: V3[]; points: { label: string | null; pos: V3 }[] } {
  const { electrodes: D, fid } = individualHead(head, seed);
  const names = head.names;
  const k = (n: string) => names.indexOf(n);
  let seq: V3[] = D.map((p) => [...p] as V3);
  if (scenario === 'skip') seq.splice(k('C3'), 1);
  if (scenario === 'double') seq.splice(k('FC1'), 0, [...seq[k('FC1')]] as V3);
  if (scenario === 'swap') [seq[k('CP1')], seq[k('CP2')]] = [seq[k('CP2')], seq[k('CP1')]];
  if (scenario === 'lifted') {
    // 15 mm outward, away from the centre of the digitized head
    const c: V3 = [0, 0, 0];
    D.forEach((p) => p.forEach((v, j) => (c[j] += v / D.length)));
    const p = seq[k('F6')];
    const u: V3 = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    const n = Math.hypot(...u);
    seq[k('F6')] = [p[0] + (15 * u[0]) / n, p[1] + (15 * u[1]) / n, p[2] + (15 * u[2]) / n];
  }
  if (scenario === 'moved') seq = seq.map((p, i) => (i >= MOVE_AFTER ? applyT(MOVE, p) : p));
  return { fid, points: seq.map((pos, i) => ({ label: i < names.length ? names[i] : null, pos })) };
}

/**
 * Checks: (1) pairs of points closer than 3 mm; (2) a similarity transform (rotation, translation, one
 * scale) onto the template, started from the fiducials and refitted three times with the fiducials and
 * the electrodes within the threshold of their template position, then every electrode whose distance
 * still exceeds the threshold; (3) electrodes more than 10 mm from the template scalp after the fit.
 */
export function checkSim(head: DigHead, grid: NearestGrid, p: CheckParams): CheckResult {
  const { fid, points } = recordPoints(head, p.scenario, p.seed);
  const duplicates: [number, number, number][] = [];
  for (let i = 0; i < points.length; i++)
    for (let j = i + 1; j < points.length; j++) {
      const d = dist(points[i].pos, points[j].pos);
      if (d < 3) duplicates.push([i, j, d]);
    }
  const idx: number[] = []; // template electrode index for each labelled point
  const src: V3[] = [];
  points.forEach((pt) => {
    if (pt.label === null) return;
    idx.push(head.names.indexOf(pt.label));
    src.push(pt.pos);
  });
  const tgt = idx.map((i) => head.pos[i]);
  const mri = FID_ORDER.map((k) => head.fiducials[k]);
  // 1. start from the fiducials (the labels play no part); 2. refit to the electrodes within the threshold
  let T = fitMatched(fid, mri, { scale: true });
  let use = src.map(() => true);
  for (let it = 0; it < 3; it++) {
    use = src.map((q, i) => dist(applyT(T, q), tgt[i]) <= p.threshold);
    T = fitMatched([...fid, ...src.filter((_, i) => use[i])], [...mri, ...tgt.filter((_, i) => use[i])], { scale: true });
  }
  const n = head.names.length;
  const mapped: (V3 | null)[] = Array(n).fill(null);
  const residual: (number | null)[] = Array(n).fill(null);
  const scalpDist: (number | null)[] = Array(n).fill(null);
  idx.forEach((e, i) => {
    const m = applyT(T, src[i]);
    mapped[e] = m;
    residual[e] = dist(m, head.pos[e]);
    scalpDist[e] = grid.nearest(m).dist;
  });
  const flagged: { index: number; reason: string }[] = [];
  for (let e = 0; e < n; e++) {
    const why: string[] = [];
    if (residual[e] === null) why.push('no point');
    else {
      if (residual[e]! > p.threshold) why.push(`${residual[e]!.toFixed(1)} mm from the template`);
      if (scalpDist[e]! > 10) why.push(`${scalpDist[e]!.toFixed(1)} mm off the scalp`);
    }
    if (why.length) flagged.push({ index: e, reason: why.join(', ') });
  }
  const labelled = new Set(points.filter((q) => q.label).map((q) => q.label));
  return {
    fid,
    points,
    T,
    mapped,
    residual,
    scalpDist,
    duplicates,
    flagged,
    nInliers: use.filter(Boolean).length,
    missing: head.names.filter((nm) => !labelled.has(nm)),
    extra: points.filter((q) => q.label === null).length,
  };
}
