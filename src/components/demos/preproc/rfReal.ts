/**
 * Re-referencing the ERP CORE averages in the browser (preprocessing/referencing and compare-references).
 * The files hold the authors' 28 scalp channels under their published reference (N170: average of
 * 33 sites; the others: mean of P9 and P10, which are not in the files). Any re-reference built from
 * these 28 channels, and the CSD, is a fixed linear transform of each time point.
 */
import { averageMatrix, csdMatrix, identity, referenceMatrix, type Matrix } from '../../../lib/dsp/reference';
import { contraIpsi, meanInWindow, type ErpcoreAverages } from '../../../lib/data/erpcore';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import type { RealRef } from './code/referencing';

export const REAL_REFS: RealRef[] = ['published', 'average', 'cz', 'fp', 'oz', 'csd'];

/** Radius of the sphere used for the CSD (m): the 10-05 sphere fitted to the 64-channel layout. */
export const CSD_RADIUS = 0.095;

const cache = new WeakMap<ErpcoreAverages, Map<RealRef, Matrix>>();

/** Matrix taking the published data (µV) to the chosen reference (µV; CSD in µV/cm²). */
export function realRefMatrix(avg: ErpcoreAverages, ref: RealRef): Matrix {
  let byRef = cache.get(avg);
  if (!byRef) cache.set(avg, (byRef = new Map()));
  const hit = byRef.get(ref);
  if (hit) return hit;
  const ch = avg.meta.channels;
  const n = ch.length;
  const idx = (names: string[]) => names.map((c) => ch.indexOf(c));
  let M: Matrix;
  switch (ref) {
    case 'average':
      M = averageMatrix(n);
      break;
    case 'cz':
      M = referenceMatrix(n, idx(['Cz']));
      break;
    case 'fp':
      M = referenceMatrix(n, idx(['FP1', 'FP2']));
      break;
    case 'oz':
      M = referenceMatrix(n, idx(['Oz']));
      break;
    case 'csd':
      // µV/m² → µV/cm²
      M = csdMatrix(avg.meta.u as Vec3[], { radius: CSD_RADIUS }).map((r) => r.map((v) => v * 1e-4));
      break;
    default:
      M = identity(n);
  }
  byRef.set(ref, M);
  return M;
}

export const isCsd = (ref: RealRef) => ref === 'csd';
export const refUnit = (ref: RealRef) => (ref === 'csd' ? 'µV/cm²' : 'µV');

/** One channel of M·X, where X = data[cond][subject] (channels × times). */
export function rerefChannel(M: Matrix, X: Float64Array[], c: number): Float64Array {
  const out = new Float64Array(X[0].length);
  const row = M[c];
  for (let j = 0; j < row.length; j++) {
    const w = row[j];
    if (w === 0) continue;
    const x = X[j];
    for (let t = 0; t < out.length; t++) out[t] += w * x[t];
  }
  return out;
}

/** All channels at one time sample of M·X. */
export function rerefSample(M: Matrix, X: Float64Array[], t: number): Float64Array {
  const out = new Float64Array(M.length);
  for (let i = 0; i < M.length; i++) {
    let s = 0;
    for (let j = 0; j < X.length; j++) s += M[i][j] * X[j][t];
    out[i] = s;
  }
  return out;
}

/** Re-referenced copy of one participant's averages (all channels). */
function rerefSubject(avg: ErpcoreAverages, M: Matrix, cond: number, s: number): Float64Array[] {
  const X = avg.data[cond][s];
  return X.map((_, c) => rerefChannel(M, X, c));
}

/**
 * The paradigm's difference wave for one participant under a reference: condition 1 − 2 at the
 * measurement channel, or contralateral − ipsilateral for N2pc and LRP.
 */
export function differenceWave(avg: ErpcoreAverages, ref: RealRef, s: number): Float64Array {
  const M = realRefMatrix(avg, ref);
  const meas = avg.meta.measurement;
  if (meas.channel.includes('/')) {
    const left = meas.channel.split('/')[0];
    const shadow: ErpcoreAverages = {
      ...avg,
      data: [[rerefSubject(avg, M, 0, s)], [rerefSubject(avg, M, 1, s)]],
    };
    const { contra, ipsi } = contraIpsi(shadow, 0, left);
    return contra.map((v, i) => v - ipsi[i]);
  }
  const c = avg.meta.channels.indexOf(meas.channel);
  const a = rerefChannel(M, avg.data[0][s], c);
  const b = rerefChannel(M, avg.data[1][s], c);
  return a.map((v, i) => v - b[i]);
}

export interface RefScores {
  scores: number[];
  mean: number;
  sd: number;
  dz: number;
}

/** Mean amplitude of the difference wave in the authors' window, per participant. */
export function refScores(avg: ErpcoreAverages, ref: RealRef, subjects?: number[]): RefScores {
  const idx = subjects ?? avg.meta.subjects.map((_, i) => i);
  const scores = idx.map((s) => meanInWindow(differenceWave(avg, ref, s), avg.times, avg.meta.measurement.window_ms));
  const n = scores.length;
  const mean = scores.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(scores.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1));
  return { scores, mean, sd, dz: mean / sd };
}
