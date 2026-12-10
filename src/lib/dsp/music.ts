/**
 * MUSIC, RAP-MUSIC and TRAP-MUSIC scans for the source/music page, following MNE-Python's
 * mne.beamformer.rap_music / trap_music (Mosher & Leahy 1999; Mäkelä et al. 2018).
 *
 * Data Y (nChan × nT) and a free-orientation leadfield G (nChan × 3·nSrc, column 3j + k) are first
 * whitened (rank-reduced whitener from the noise covariance; with no covariance, the average
 * reference is removed through an orthonormal basis, which is what MNE's whitener does for an ad hoc
 * covariance up to a scale). The signal subspace Φ is spanned by the r leading eigenvectors of Y Yᵀ.
 * For each source the subspace correlation is the largest canonical correlation between the span of
 * its leadfield columns and Φ; RAP-MUSIC repeatedly projects found topographies out of G and Φ.
 */
import { eigSym } from './linalg';
import { makeWhitener } from './inverse';

export interface FreeGain {
  /** nChan × (nSrc·3), row-major; column 3j + k. */
  G: ArrayLike<number>;
  nChan: number;
  nSrc: number;
}

/** Whitening matrix (rank × nChan). With no noise covariance: an orthonormal basis of the space
 * orthogonal to the constant vector (average reference), i.e. MNE's whitener for equal noise. */
export function musicWhitener(nChan: number, noiseCov?: ArrayLike<number>, avgRef = true): { W: Float64Array; rank: number } {
  if (noiseCov) {
    const wh = makeWhitener(noiseCov, nChan, { avgRef });
    return { W: wh.W, rank: wh.rank };
  }
  if (!avgRef) {
    const W = new Float64Array(nChan * nChan);
    for (let i = 0; i < nChan; i++) W[i * nChan + i] = 1;
    return { W, rank: nChan };
  }
  const I = new Float64Array(nChan * nChan);
  for (let i = 0; i < nChan; i++) I[i * nChan + i] = 1;
  return { W: makeWhitener(I, nChan, { avgRef: true }).W, rank: nChan - 1 };
}

function whitenMat(W: Float64Array, rank: number, nChan: number, A: ArrayLike<number>, nCol: number): Float64Array {
  const out = new Float64Array(rank * nCol);
  for (let k = 0; k < rank; k++)
    for (let c = 0; c < nChan; c++) {
      const w = W[k * nChan + c];
      if (w === 0) continue;
      for (let j = 0; j < nCol; j++) out[k * nCol + j] += w * A[c * nCol + j];
    }
  return out;
}

/** Eigenvalues (descending) of the whitened data covariance Y Yᵀ, and the signal subspace basis
 * (rank × r, columns) for r components. */
export function signalSubspace(Yw: Float64Array, m: number, nT: number, r: number): { values: Float64Array; phi: Float64Array } {
  const C = new Float64Array(m * m);
  for (let i = 0; i < m; i++)
    for (let j = i; j < m; j++) {
      let s = 0;
      for (let t = 0; t < nT; t++) s += Yw[i * nT + t] * Yw[j * nT + t];
      C[i * m + j] = s;
      C[j * m + i] = s;
    }
  const { values, vectors } = eigSym(C, m);
  const phi = new Float64Array(m * r);
  for (let i = 0; i < m; i++) for (let k = 0; k < r; k++) phi[i * r + k] = vectors[i * m + k];
  return { values, phi };
}

/** 3 × 3 symmetric eigendecomposition helper (descending). */
function eig3(A: Float64Array) {
  return eigSym(A, 3);
}

/**
 * Subspace correlation between span(Gk) (m × 3, columns) and an orthonormal basis Φ (m × r).
 * Follows MNE's _compute_subcorr (rank of Gk at least 2, relative tolerance 1e-6). Returns the
 * correlation and the source orientation (unit, in the coordinates of Gk's columns).
 */
export function subspaceCorr(Gk: Float64Array, m: number, phi: Float64Array, r: number): { corr: number; ori: [number, number, number] } {
  // Gk = U S Vᵀ via eig of GkᵀGk (3 × 3).
  const GtG = new Float64Array(9);
  for (let a = 0; a < 3; a++)
    for (let b = a; b < 3; b++) {
      let s = 0;
      for (let i = 0; i < m; i++) s += Gk[i * 3 + a] * Gk[i * 3 + b];
      GtG[a * 3 + b] = s;
      GtG[b * 3 + a] = s;
    }
  const { values, vectors } = eig3(GtG);
  const S = Array.from(values, (v) => Math.sqrt(Math.max(v, 0)));
  if (!(S[0] > 0)) return { corr: 0, ori: [0, 0, 0] };
  let rank = S.filter((s) => s > S[0] * 1e-6).length;
  rank = Math.max(rank, 2);
  // U columns: Gk v_q / s_q
  const U = new Float64Array(m * rank);
  for (let q = 0; q < rank; q++) {
    const sq = S[q] || 1e-300;
    for (let i = 0; i < m; i++) {
      let s = 0;
      for (let a = 0; a < 3; a++) s += Gk[i * 3 + a] * vectors[a * 3 + q];
      U[i * rank + q] = s / sq;
    }
  }
  // T = Uᵀ Φ (rank × r); its largest singular value via eig of T Tᵀ (rank × rank).
  const T = new Float64Array(rank * r);
  for (let q = 0; q < rank; q++)
    for (let k = 0; k < r; k++) {
      let s = 0;
      for (let i = 0; i < m; i++) s += U[i * rank + q] * phi[i * r + k];
      T[q * r + k] = s;
    }
  const TTt = new Float64Array(rank * rank);
  for (let a = 0; a < rank; a++)
    for (let b = a; b < rank; b++) {
      let s = 0;
      for (let k = 0; k < r; k++) s += T[a * r + k] * T[b * r + k];
      TTt[a * rank + b] = s;
      TTt[b * rank + a] = s;
    }
  const e = eigSym(TTt, rank);
  const corr = Math.sqrt(Math.max(e.values[0], 0));
  // orientation X = V S⁻¹ Uc[:, 0]
  const x: [number, number, number] = [0, 0, 0];
  for (let a = 0; a < 3; a++) {
    let s = 0;
    for (let q = 0; q < rank; q++) s += (vectors[a * 3 + q] / (S[q] || 1e-300)) * e.vectors[q * rank + 0];
    x[a] = s;
  }
  const n = Math.hypot(...x) || 1;
  return { corr: Math.min(corr, 1), ori: [x[0] / n, x[1] / n, x[2] / n] };
}

function columnsOf(Gw: Float64Array, m: number, nCol: number, j: number, out: Float64Array) {
  for (let i = 0; i < m; i++) for (let a = 0; a < 3; a++) out[i * 3 + a] = Gw[i * nCol + 3 * j + a];
  return out;
}

export interface MusicPrep {
  Gw: Float64Array;
  Yw: Float64Array;
  m: number;
  nT: number;
  nSrc: number;
  eig: Float64Array;
}

/** Whiten the leadfield and the data (Y: nChan × nT row-major). */
export function prepareMusic(gain: FreeGain, Y: ArrayLike<number>, nT: number, noiseCov?: ArrayLike<number>): MusicPrep {
  const { W, rank } = musicWhitener(gain.nChan, noiseCov);
  const nCol = gain.nSrc * 3;
  const Gw = whitenMat(W, rank, gain.nChan, gain.G, nCol);
  const Yw = whitenMat(W, rank, gain.nChan, Y, nT);
  const { values } = signalSubspace(Yw, rank, nT, 1);
  return { Gw, Yw, m: rank, nT, nSrc: gain.nSrc, eig: values };
}

/** Plain MUSIC scan: subspace correlation of every source with the r-dimensional signal subspace. */
export function musicScan(prep: MusicPrep, r: number): { corr: Float64Array; ori: Float64Array } {
  const { phi } = signalSubspace(prep.Yw, prep.m, prep.nT, r);
  return scanWith(prep.Gw, prep.m, prep.nSrc, phi, r);
}

function scanWith(Gw: Float64Array, m: number, nSrc: number, phi: Float64Array, r: number) {
  const corr = new Float64Array(nSrc);
  const ori = new Float64Array(nSrc * 3);
  const buf = new Float64Array(m * 3);
  const nCol = nSrc * 3;
  for (let j = 0; j < nSrc; j++) {
    const s = subspaceCorr(columnsOf(Gw, m, nCol, j, buf), m, phi, r);
    corr[j] = s.corr;
    ori.set(s.ori, 3 * j);
  }
  return { corr, ori };
}

export interface RapStep {
  /** Subspace correlation map at this step (before picking). */
  corr: Float64Array;
  source: number;
  ori: [number, number, number];
  peak: number;
}

/**
 * RAP-MUSIC (or TRAP-MUSIC with trap = true) for nDipoles sources with an nDipoles-dimensional
 * signal subspace, as MNE. Returns each step's scan map and pick, and the GOF of the final
 * least-squares fit of all found topographies (on whitened data).
 */
export function rapMusic(prep: MusicPrep, nDipoles: number, opts: { trap?: boolean; rank?: number } = {}): { steps: RapStep[]; gof: number; gofTimes: Float64Array; amplitudes: Float64Array } {
  const { m, nSrc, nT } = prep;
  const r0 = opts.rank ?? nDipoles;
  const { phi } = signalSubspace(prep.Yw, m, nT, r0);
  const nCol = nSrc * 3;
  let Gp = Float64Array.from(prep.Gw);
  let phiP = Float64Array.from(phi);
  let r = r0;
  const A: Float64Array[] = [];
  const steps: RapStep[] = [];
  const buf = new Float64Array(m * 3);
  for (let k = 0; k < nDipoles; k++) {
    const { corr, ori } = scanWith(Gp, m, nSrc, phiP, r);
    let best = 0;
    for (let j = 1; j < nSrc; j++) if (corr[j] > corr[best]) best = j;
    const o: [number, number, number] = [ori[3 * best], ori[3 * best + 1], ori[3 * best + 2]];
    steps.push({ corr, source: best, ori: o, peak: corr[best] });
    // topography from the UNPROJECTED whitened leadfield
    columnsOf(prep.Gw, m, nCol, best, buf);
    const a = new Float64Array(m);
    for (let i = 0; i < m; i++) a[i] = buf[i * 3] * o[0] + buf[i * 3 + 1] * o[1] + buf[i * 3 + 2] * o[2];
    A.push(a);
    // P = I − U Uᵀ with U an orthonormal basis of span(A) (Gram–Schmidt)
    const U: Float64Array[] = [];
    for (const v of A) {
      const u = Float64Array.from(v);
      for (const w of U) {
        let d = 0;
        for (let i = 0; i < m; i++) d += u[i] * w[i];
        for (let i = 0; i < m; i++) u[i] -= d * w[i];
      }
      let n = 0;
      for (let i = 0; i < m; i++) n += u[i] * u[i];
      n = Math.sqrt(n);
      if (n > 1e-12) {
        for (let i = 0; i < m; i++) u[i] /= n;
        U.push(u);
      }
    }
    const proj = (X: Float64Array, nc: number) => {
      const out = Float64Array.from(X);
      for (const u of U)
        for (let j = 0; j < nc; j++) {
          let d = 0;
          for (let i = 0; i < m; i++) d += u[i] * X[i * nc + j];
          for (let i = 0; i < m; i++) out[i * nc + j] -= d * u[i];
        }
      return out;
    };
    Gp = proj(prep.Gw, nCol);
    let phiNew = proj(phi, r0);
    if (opts.trap) {
      // As MNE: after the k-th pick (k from 0), keep the n_dipoles − k columns of the projected
      // subspace with the largest eigenvalues (our columns are in descending order).
      const keep = Math.max(1, nDipoles - k);
      const out = new Float64Array(m * keep);
      for (let i = 0; i < m; i++) for (let q = 0; q < keep; q++) out[i * keep + q] = phiNew[i * r0 + q];
      phiNew = out;
      r = keep;
    }
    phiP = phiNew;
    if (!opts.trap) r = r0;
  }
  // final least squares of the whitened data on the found topographies
  const nd = A.length;
  const M = new Float64Array(m * nd);
  for (let i = 0; i < m; i++) for (let k = 0; k < nd; k++) M[i * nd + k] = A[k][i];
  const AtA = new Float64Array(nd * nd);
  for (let a = 0; a < nd; a++) for (let b = 0; b < nd; b++) {
    let s = 0;
    for (let i = 0; i < m; i++) s += M[i * nd + a] * M[i * nd + b];
    AtA[a * nd + b] = s;
  }
  const inv = invSmall(AtA, nd);
  let tot = 0;
  let res = 0;
  const amplitudes = new Float64Array(nd * nT);
  const gofTimes = new Float64Array(nT);
  for (let t = 0; t < nT; t++) {
    let tt = 0;
    let rt = 0;
    const aty = new Float64Array(nd);
    for (let k = 0; k < nd; k++) for (let i = 0; i < m; i++) aty[k] += M[i * nd + k] * prep.Yw[i * nT + t];
    const x = new Float64Array(nd);
    for (let a = 0; a < nd; a++) for (let b = 0; b < nd; b++) x[a] += inv[a * nd + b] * aty[b];
    for (let k = 0; k < nd; k++) amplitudes[k * nT + t] = x[k];
    for (let i = 0; i < m; i++) {
      let e = prep.Yw[i * nT + t];
      tt += e * e;
      for (let k = 0; k < nd; k++) e -= M[i * nd + k] * x[k];
      rt += e * e;
    }
    tot += tt;
    res += rt;
    gofTimes[t] = tt > 0 ? 1 - rt / tt : 0;
  }
  return { steps, gof: 1 - res / tot, gofTimes, amplitudes };
}

function invSmall(A: Float64Array, n: number): Float64Array {
  const M = Float64Array.from(A);
  const I = new Float64Array(n * n);
  for (let i = 0; i < n; i++) I[i * n + i] = 1;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r * n + c]) > Math.abs(M[p * n + c])) p = r;
    if (p !== c)
      for (let k = 0; k < n; k++) {
        [M[c * n + k], M[p * n + k]] = [M[p * n + k], M[c * n + k]];
        [I[c * n + k], I[p * n + k]] = [I[p * n + k], I[c * n + k]];
      }
    const d = M[c * n + c] || 1e-300;
    for (let k = 0; k < n; k++) {
      M[c * n + k] /= d;
      I[c * n + k] /= d;
    }
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r * n + c];
      if (f === 0) continue;
      for (let k = 0; k < n; k++) {
        M[r * n + k] -= f * M[c * n + k];
        I[r * n + k] -= f * I[c * n + k];
      }
    }
  }
  return I;
}
