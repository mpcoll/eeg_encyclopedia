/**
 * Shared processing for the real-data demos of preprocessing/bad-channels: the 30 scalp channels
 * of an ERP CORE raw excerpt, PREP-style detection metrics, a leave-one-out spline predictability
 * score (a deterministic cousin of PREP's RANSAC) and a PREP-style robust average reference.
 */
import { ERPCORE_SCALP, type ErpcoreRaw } from '../../../lib/data/erpcoreRaw';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import {
  badWindowFraction,
  deviationZ,
  hfNoiseZ,
  highpass,
  lowpass,
  maxCorrelations,
  median,
} from '../../../lib/dsp/badChannels';
import { splineMatrix } from '../erp/ecTopo';

/**
 * Directions of the 30 ERP CORE scalp electrodes as MNE's interpolate_bads sees them: positions of
 * the colin27_1005 montage in MNE's head frame, minus the automatic origin (a sphere fitted to these
 * 30 positions, (-0.8, 13.6, 40.6) mm), normalized. Used for all spline computations, so that the
 * demos match interpolate_bads(origin="auto"). The data files' `u` (centre of a 66-electrode fit)
 * is used for drawing. Computed with MNE 1.13 from create_info + set_montage('colin27_1005') and
 * mne.bem._check_origin('auto', info).
 */
export const ERPCORE_U_MNE: Vec3[] = [
  [-0.28357, 0.9514, -0.12013],
  [-0.52627, 0.75395, 0.39318],
  [-0.75724, 0.63375, -0.15796],
  [-0.66428, 0.47345, 0.57843],
  [-0.71624, 0.10505, 0.6899],
  [-0.94027, 0.06554, 0.33407],
  [-0.54772, -0.58421, 0.59892],
  [-0.79728, -0.60356, 0.00714],
  [-0.73038, -0.57308, -0.37166],
  [-0.57495, -0.81477, 0.0747],
  [-0.38321, -0.82078, 0.42363],
  [-0.3073, -0.94102, 0.14161],
  [-0.01267, -0.97883, 0.2043],
  [-0.00861, -0.56439, 0.82546],
  [-0.00687, -0.23266, 0.97253],
  [0.27409, 0.95407, -0.12093],
  [-0.00413, 0.78897, 0.61442],
  [0.52687, 0.76123, 0.37805],
  [0.75461, 0.63585, -0.16203],
  [0.6646, 0.47682, 0.57528],
  [-0.00462, 0.50153, 0.86513],
  [-0.00559, 0.1391, 0.99026],
  [0.71942, 0.10817, 0.6861],
  [0.94157, 0.06928, 0.32961],
  [0.54688, -0.58218, 0.60166],
  [0.78929, -0.61399, 0.00642],
  [0.71778, -0.58671, -0.37492],
  [0.56031, -0.82492, 0.07458],
  [0.36305, -0.83181, 0.41987],
  [0.28683, -0.94738, 0.14213],
];

export interface Scalp {
  /** MNE spelling (Fp1, Fp2). */
  names: string[];
  /** Directions for drawing (the data file's `u`). */
  u: Vec3[];
  /** Directions for spline interpolation (MNE's automatic origin). */
  ui: Vec3[];
  /** µV, as recorded (single-ended, not re-referenced). */
  x: Float64Array[];
  fs: number;
  times: Float64Array;
}

export function scalpOf(raw: ErpcoreRaw): Scalp {
  const n = ERPCORE_SCALP.length;
  if (!raw.meta.u) throw new Error('Electrode positions missing');
  return {
    names: raw.meta.channels_mne.slice(0, n),
    u: raw.meta.u.slice(0, n) as Vec3[],
    ui: ERPCORE_U_MNE,
    x: raw.data.slice(0, n),
    fs: raw.meta.sfreq,
    times: raw.times,
  };
}

export type RefMode = 'p9p10' | 'average' | 'none';

/** The reference signal for a mode (zeros for 'none'). */
export function refSignal(x: Float64Array[], names: string[], mode: RefMode): Float64Array {
  const n = x[0].length;
  const r = new Float64Array(n);
  if (mode === 'none') return r;
  const idx = mode === 'p9p10' ? [names.indexOf('P9'), names.indexOf('P10')] : x.map((_, i) => i);
  for (const i of idx) for (let t = 0; t < n; t++) r[t] += x[i][t] / idx.length;
  return r;
}

export function subtract(x: Float64Array[], r: ArrayLike<number>): Float64Array[] {
  return x.map((c) => Float64Array.from(c, (v, t) => v - r[t]));
}

/** High-passed (1 Hz, like pyprep's detrend) and additionally 50 Hz low-passed copies. */
export function prepFilter(s: Scalp): { hp: Float64Array[]; lp: Float64Array[] } {
  const hp = s.x.map((c) => highpass(c, s.fs, 0.5, 1));
  const lp = hp.map((c) => lowpass(c, s.fs, 45, 50));
  return { hp, lp };
}

export interface Thresholds {
  deviation: number;
  hf: number;
  corr: number;
  /** Predictability: correlation threshold (PREP's RANSAC uses 0.75). */
  pred: number;
}
export const PREP_THRESHOLDS: Thresholds = { deviation: 5, hf: 5, corr: 0.4, pred: 0.75 };
export const CORR_FRACTION = 0.01;
export const PRED_FRACTION = 0.4;
export const PRED_WIN_S = 5;

export interface Metrics {
  devZ: number[];
  hfZ: number[];
  /** Fraction of 1 s windows whose maximum correlation is below the threshold. */
  corrFrac: number[];
  maxCorr: Float64Array[];
  /** Fraction of 5 s windows where the spline prediction correlates below the threshold (null if not computed). */
  predFrac: number[] | null;
}

/**
 * Leave-one-out spline prediction of each channel from the others (excluding `exclude`), and the
 * fraction of `win`-sample windows where prediction and channel correlate below `thr`.
 */
export function predictability(lp: Float64Array[], u: Vec3[], win: number, thr: number, exclude: boolean[]): number[] {
  const nCh = lp.length;
  const n = lp[0].length;
  const nWin = Math.floor(n / win);
  return lp.map((x, c) => {
    const pred = lp.map((_, j) => j).filter((j) => j !== c && !exclude[j]);
    const w = splineMatrix(pred.map((j) => u[j]), [u[c]])[0]!;
    const p = new Float64Array(n);
    pred.forEach((j, k) => {
      const wk = w[k];
      const xj = lp[j];
      for (let t = 0; t < n; t++) p[t] += wk * xj[t];
    });
    let bad = 0;
    for (let k = 0; k < nWin; k++) if (corrRange(x, p, k * win, (k + 1) * win) < thr) bad++;
    return nCh > 1 && nWin ? bad / nWin : 0;
  });
}

function corrRange(a: ArrayLike<number>, b: ArrayLike<number>, i0: number, i1: number): number {
  const len = i1 - i0;
  let ma = 0;
  let mb = 0;
  for (let i = i0; i < i1; i++) {
    ma += a[i];
    mb += b[i];
  }
  ma /= len;
  mb /= len;
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (let i = i0; i < i1; i++) {
    const da = a[i] - ma;
    const db = b[i] - mb;
    sab += da * db;
    saa += da * da;
    sbb += db * db;
  }
  return saa > 0 && sbb > 0 ? sab / Math.sqrt(saa * sbb) : 0;
}

/** Deviation, HF-noise and correlation metrics (pyprep's definitions; correlation threshold applied). */
export function metricsOf(hp: Float64Array[], lp: Float64Array[], fs: number, corrThr: number): Omit<Metrics, 'predFrac'> {
  const devZ = deviationZ(hp).z;
  const hfZ = hfNoiseZ(hp, lp).z;
  const maxCorr = maxCorrelations(lp, Math.round(fs));
  return { devZ, hfZ, maxCorr, corrFrac: maxCorr.map((m) => badWindowFraction(m, corrThr)) };
}

export interface Flags {
  deviation: boolean[];
  hf: boolean[];
  corr: boolean[];
  pred: boolean[];
  any: boolean[];
}

export function flagsOf(m: Metrics, t: Thresholds): Flags {
  const deviation = m.devZ.map((z) => Math.abs(z) > t.deviation || !Number.isFinite(z));
  const hf = m.hfZ.map((z) => z > t.hf || !Number.isFinite(z));
  const corr = m.corrFrac.map((f) => f > CORR_FRACTION);
  const pred = m.predFrac ? m.predFrac.map((f) => f > PRED_FRACTION) : deviation.map(() => false);
  const any = deviation.map((_, i) => deviation[i] || hf[i] || corr[i] || pred[i]);
  return { deviation, hf, corr, pred, any };
}

/** Values of the `bad` channels interpolated (spherical splines) from the others, sample by sample. */
export function interpolateBads(x: Float64Array[], u: Vec3[], bad: boolean[]): Float64Array[] {
  const good = x.map((_, i) => i).filter((i) => !bad[i]);
  const badIdx = x.map((_, i) => i).filter((i) => bad[i]);
  if (!badIdx.length) return x;
  const W = splineMatrix(good.map((i) => u[i]), badIdx.map((i) => u[i]));
  const out = x.slice();
  const n = x[0].length;
  badIdx.forEach((b, k) => {
    const w = W[k]!;
    const y = new Float64Array(n);
    good.forEach((g, j) => {
      const wj = w[j];
      const xg = x[g];
      for (let t = 0; t < n; t++) y[t] += wj * xg[t];
    });
    out[b] = y;
  });
  return out;
}

function meanSignal(x: Float64Array[]): Float64Array {
  const n = x[0].length;
  const r = new Float64Array(n);
  for (const c of x) for (let t = 0; t < n; t++) r[t] += c[t] / x.length;
  return r;
}

function medianSignal(x: Float64Array[]): Float64Array {
  const n = x[0].length;
  const r = new Float64Array(n);
  const col = new Float64Array(x.length);
  for (let t = 0; t < n; t++) {
    for (let c = 0; c < x.length; c++) col[c] = x[c][t];
    r[t] = median(col);
  }
  return r;
}

/**
 * PREP-style robust average reference (Bigdely-Shamlo et al., 2015), simplified: detect noisy
 * channels on data referenced to the channel median, then repeat {average of all channels with the
 * noisy ones interpolated; detect again on data referenced to it; add the new noisy channels} until
 * the set stops growing (at most 4 detection passes). Detection uses deviation, HF noise and
 * correlation (no RANSAC). With `fixed`, the given channels are interpolated instead and nothing is
 * detected. Returns the reference in the high-passed domain.
 */
export function robustReference(hp: Float64Array[], lp: Float64Array[], u: Vec3[], fs: number, t: Thresholds = PREP_THRESHOLDS, fixed?: boolean[]) {
  if (fixed) return { bad: fixed, ref: meanSignal(interpolateBads(hp, u, fixed)), passes: 0 };
  const detect = (h: Float64Array[], l: Float64Array[]) => {
    const m = { ...metricsOf(h, l, fs, t.corr), predFrac: null };
    return flagsOf(m, t).any;
  };
  const med = medianSignal(hp);
  const H0 = subtract(hp, med);
  let bad = detect(H0, H0.map((c) => lowpass(c, fs, 45, 50)));
  let ref = meanSignal(interpolateBads(hp, u, bad));
  let passes = 1;
  while (passes < 4) {
    // The reference is a linear combination of channels, so its low-passed version is the same
    // combination of the low-passed channels.
    const refLp = meanSignal(interpolateBads(lp, u, bad));
    const now = detect(subtract(hp, ref), subtract(lp, refLp));
    passes++;
    const merged = bad.map((b, i) => b || now[i]);
    if (merged.every((b, i) => b === bad[i])) break;
    bad = merged;
    ref = meanSignal(interpolateBads(hp, u, bad));
  }
  return { bad, ref, passes };
}

/** Indices of the k electrodes nearest to electrode i (by angle on the sphere). */
export function nearest(u: Vec3[], i: number, k: number): number[] {
  return u
    .map((v, j) => ({ j, d: -(v[0] * u[i][0] + v[1] * u[i][1] + v[2] * u[i][2]) }))
    .filter((o) => o.j !== i)
    .sort((a, b) => a.d - b.d)
    .slice(0, k)
    .map((o) => o.j);
}
