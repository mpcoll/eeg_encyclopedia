/**
 * Bad channels and the reference, on a raw ERP CORE recording (participant 31, 150 s, two channels
 * with heavy 60 Hz line noise: F3 and C4). Every option (dropping or interpolating the bad channels,
 * then referencing) is a fixed matrix M applied to the recorded channels, so the 57–63 Hz power of
 * every output channel is the diagonal of M S Mᵀ, where S is the band's cross-spectral matrix of the
 * recording, and the rank of the data is the rank of M C Mᵀ (C = covariance).
 */
import { csdMatrix, eigSym, identity, type Matrix } from '../../../lib/dsp/reference';
import { getWindow, dft } from '../../../lib/dsp/spectrum';
import { ERPCORE_SCALP, type ErpcoreRaw } from '../../../lib/data/erpcoreRaw';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import { splineMatrix } from '../erp/ecTopo';

export type RawRef = 'none' | 'p9p10' | 'average' | 'cz' | 'csd';
export type BadMode = 'keep' | 'drop' | 'interpolate';
export const RAW_REF_LABEL: Record<RawRef, string> = {
  none: 'As recorded (CMS/DRL)',
  p9p10: 'P9 + P10',
  average: 'Average',
  cz: 'Cz',
  csd: 'CSD',
};
export const BAD = ['F3', 'C4'];
/** Line-noise band (Hz) and Welch segment length (samples at 256 Hz: 10 s, Hamming, no overlap; MNE's defaults otherwise). */
export const BAND: [number, number] = [57, 63];
export const N_FFT = 2560;

export interface RawPre {
  names: string[];
  u: Vec3[];
  /** Band cross-spectral matrix (µV², real part), integrated over the band. */
  S: Float64Array[];
  /** Covariance of the recording (µV²). */
  C: Float64Array[];
}

/** Scalp channels only (the 30 in ERPCORE_SCALP order), cross-spectra and covariance. */
export function precomputeRaw(raw: ErpcoreRaw): RawPre {
  const idx = ERPCORE_SCALP.map((c) => raw.meta.channels.indexOf(c));
  const X = idx.map((i) => raw.data[i]);
  const n = X.length;
  const sf = raw.meta.sfreq;
  const w = getWindow('hamming', N_FFT);
  let s2 = 0;
  for (const v of w) s2 += v * v;
  const k0 = Math.ceil((BAND[0] * N_FFT) / sf - 1e-9);
  const k1 = Math.floor((BAND[1] * N_FFT) / sf + 1e-9);
  const nb = k1 - k0 + 1;
  const S = Array.from({ length: n }, () => new Float64Array(n));
  const nSeg = Math.floor(X[0].length / N_FFT);
  const re = Array.from({ length: n }, () => new Float64Array(nb));
  const im = Array.from({ length: n }, () => new Float64Array(nb));
  for (let s = 0; s < nSeg; s++) {
    for (let c = 0; c < n; c++) {
      const r = new Float64Array(N_FFT);
      const i0 = new Float64Array(N_FFT);
      let mean = 0;
      for (let t = 0; t < N_FFT; t++) mean += X[c][s * N_FFT + t] / N_FFT;
      for (let t = 0; t < N_FFT; t++) r[t] = (X[c][s * N_FFT + t] - mean) * w[t];
      dft(r, i0);
      for (let k = 0; k < nb; k++) {
        re[c][k] = r[k0 + k];
        im[c][k] = i0[k0 + k];
      }
    }
    // one-sided density × bin width, summed over the band: 2 |X|² / (fs Σw²) × fs / N_FFT
    const scale = 2 / (s2 * N_FFT) / nSeg;
    for (let a = 0; a < n; a++)
      for (let b = a; b < n; b++) {
        let v = 0;
        for (let k = 0; k < nb; k++) v += re[a][k] * re[b][k] + im[a][k] * im[b][k];
        S[a][b] += v * scale;
        if (b !== a) S[b][a] = S[a][b];
      }
  }
  const T = X[0].length;
  const mu = X.map((x) => x.reduce((p, q) => p + q, 0) / T);
  const C = Array.from({ length: n }, () => new Float64Array(n));
  for (let a = 0; a < n; a++)
    for (let b = a; b < n; b++) {
      let v = 0;
      for (let t = 0; t < T; t++) v += (X[a][t] - mu[a]) * (X[b][t] - mu[b]);
      C[a][b] = C[b][a] = v / (T - 1);
    }
  return { names: [...ERPCORE_SCALP], u: raw.meta.u as Vec3[], S, C };
}

/**
 * The transform for one choice. Rows and columns follow the 30 scalp channels; with 'drop', the bad
 * channels' rows are zero (they are left out of everything, including the average).
 */
export function rawMatrix(pre: RawPre, ref: RawRef, bad: BadMode): Matrix {
  const n = pre.names.length;
  const badIdx = BAD.map((b) => pre.names.indexOf(b));
  const good = pre.names.map((_, i) => i).filter((i) => !badIdx.includes(i));
  // Step 1: bad channels
  let P: Matrix = identity(n);
  if (bad === 'drop') for (const b of badIdx) P[b] = new Float64Array(n);
  if (bad === 'interpolate') {
    // spherical splines from the good channels (MNE interpolate_bads, method 'spline')
    const W = splineMatrix(good.map((i) => pre.u[i]), badIdx.map((i) => pre.u[i]));
    badIdx.forEach((b, k) => {
      const row = new Float64Array(n);
      good.forEach((g, j) => (row[g] = W[k]![j]));
      P[b] = row;
    });
  }
  const present = bad === 'drop' ? good : pre.names.map((_, i) => i);
  // Step 2: reference (on the channels present)
  let R: Matrix = identity(n);
  const sub = (refIdx: number[]) => {
    const M = identity(n);
    for (const i of present) for (const j of refIdx) M[i][j] -= 1 / refIdx.length;
    for (let i = 0; i < n; i++) if (!present.includes(i)) M[i] = new Float64Array(n);
    return M;
  };
  if (ref === 'p9p10') R = sub([pre.names.indexOf('P9'), pre.names.indexOf('P10')]);
  if (ref === 'cz') R = sub([pre.names.indexOf('Cz')]);
  if (ref === 'average') R = sub(present);
  if (ref === 'csd') {
    const C = csdMatrix(present.map((i) => pre.u[i]), { radius: 0.095 });
    R = Array.from({ length: n }, () => new Float64Array(n));
    present.forEach((i, a) => present.forEach((j, b) => (R[i][j] = C[a][b] * 1e-4))); // µV/cm²
  }
  if (ref === 'none' && bad === 'drop') for (const b of badIdx) R[b] = new Float64Array(n);
  // M = R · P
  return R.map((r) => {
    const out = new Float64Array(n);
    for (let j = 0; j < n; j++) if (r[j] !== 0) for (let k = 0; k < n; k++) out[k] += r[j] * P[j][k];
    return out;
  });
}

/** Diagonal of M A Mᵀ. */
export function quadDiag(M: Matrix, A: Float64Array[]): Float64Array {
  return Float64Array.from(M, (r) => {
    let s = 0;
    for (let a = 0; a < r.length; a++) {
      if (r[a] === 0) continue;
      let t = 0;
      for (let b = 0; b < r.length; b++) t += A[a][b] * r[b];
      s += r[a] * t;
    }
    return s;
  });
}

/** Numerical rank of M C Mᵀ (eigenvalues above 1e-9 of the largest). */
export function rawRank(M: Matrix, C: Float64Array[]): number {
  const n = M.length;
  const MC = M.map((r) => Float64Array.from({ length: n }, (_, b) => r.reduce((s, v, a) => s + v * C[a][b], 0)));
  const K = MC.map((r) => Array.from({ length: n }, (_, j) => r.reduce((s, v, b) => s + v * M[j][b], 0)));
  const { w } = eigSym(K);
  const max = Math.max(...w);
  return w.filter((x) => x > 1e-9 * max).length;
}
