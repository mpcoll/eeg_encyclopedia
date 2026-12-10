/**
 * Linear inverse solutions for EEG source localization, following MNE-Python 1.13 step by step so
 * that the browser reproduces MNE's numbers (tested against MNE in __tests__/inverse.test.ts):
 *
 *   minimum-norm family  mne.minimum_norm.make_inverse_operator + apply_inverse
 *                        (fixed orientation, methods MNE, dSPM, sLORETA, eLORETA)
 *   LCMV beamformer      mne.beamformer.make_lcmv + apply_lcmv (fixed orientation)
 *   resolution           mne.minimum_norm.make_inverse_resolution_matrix (columns = PSFs, rows = CTFs)
 *
 * Conventions:
 *  - G is nChan × nSrc, row-major, in µV per nA·m; data in µV, covariances in µV²; source estimates
 *    in nA·m (MNE, eLORETA, LCMV unit-gain) or dimensionless (dSPM, sLORETA, LCMV unit-noise-gain).
 *  - With `avgRef` (default true), EEG is assumed average-referenced: the forward, the noise
 *    covariance and the data are projected with P = I − 11ᵀ/n and the rank is n − 1, as MNE does
 *    with an average-reference projector. One difference from MNE: MNE computes the depth prior from
 *    the forward before projection, here from the G you pass (the loader returns G already
 *    average-referenced). The fixtures are generated with an average-referenced forward, so they
 *    match exactly; on unprojected forwards the depth weights differ by a few per cent.
 *  - Depth weighting for fixed orientation uses the column norms of the fixed G (MNE's behaviour
 *    with `allow_fixed_depth=True`). MNE's default fixed inverse instead takes the normal component of
 *    a free-orientation depth prior (spectral norm of each 3-column block), which weights slightly
 *    less.
 *  - nave = 1 (the noise covariance is used as given; scale it by 1/nave for averaged data).
 */
import { eigSym, matvec } from './linalg';

export interface GainMatrix {
  /** nChan × nSrc, row-major. */
  G: ArrayLike<number>;
  nChan: number;
  nSrc: number;
}

export interface Whitener {
  /** rank × nChan, row-major: rows are eigenvectors of the (projected) noise covariance scaled by
   * 1/√eigenvalue. */
  W: Float64Array;
  rank: number;
  nChan: number;
  /** Eigenvalues kept (descending). */
  eig: Float64Array;
}

/** Average-reference projector applied to a symmetric n × n matrix: P C P. */
export function projectCov(C: ArrayLike<number>, n: number): Float64Array {
  const rowMean = new Float64Array(n);
  let all = 0;
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < n; j++) s += C[i * n + j];
    rowMean[i] = s / n;
    all += s;
  }
  all /= n * n;
  const out = new Float64Array(n * n);
  // (PCP)_ij = C_ij − r_i − r_j + m  (C symmetric: column means = row means)
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out[i * n + j] = C[i * n + j] - rowMean[i] - rowMean[j] + all;
  return out;
}

/** Average-reference a matrix with nChan rows (each column minus its mean). Returns a copy. */
export function avgRefRows(A: ArrayLike<number>, nRow: number, nCol: number): Float64Array {
  const out = Float64Array.from(A as ArrayLike<number>);
  for (let j = 0; j < nCol; j++) {
    let s = 0;
    for (let i = 0; i < nRow; i++) s += out[i * nCol + j];
    s /= nRow;
    for (let i = 0; i < nRow; i++) out[i * nCol + j] -= s;
  }
  return out;
}

/** Whitener from a noise covariance (MNE compute_whitener with pca=True). With avgRef the covariance
 * is projected first and the smallest eigenvalue dropped (rank n − 1). */
export function makeWhitener(noiseCov: ArrayLike<number>, nChan: number, opts: { avgRef?: boolean; rank?: number } = {}): Whitener {
  const avgRef = opts.avgRef ?? true;
  const C = avgRef ? projectCov(noiseCov, nChan) : Float64Array.from(noiseCov as ArrayLike<number>);
  const rank = opts.rank ?? (avgRef ? nChan - 1 : nChan);
  const { values, vectors } = eigSym(C, nChan);
  const W = new Float64Array(rank * nChan);
  const eig = new Float64Array(rank);
  for (let k = 0; k < rank; k++) {
    const l = values[k];
    eig[k] = l;
    const f = l > 0 ? 1 / Math.sqrt(l) : 0;
    for (let c = 0; c < nChan; c++) W[k * nChan + c] = vectors[c * nChan + k] * f;
  }
  return { W, rank, nChan, eig };
}

/** Whitened gain W·G (rank × nSrc). */
export function whitenGain(wh: Whitener, gain: GainMatrix): Float64Array {
  const { W, rank, nChan } = wh;
  const { G, nSrc } = gain;
  const out = new Float64Array(rank * nSrc);
  for (let k = 0; k < rank; k++)
    for (let c = 0; c < nChan; c++) {
      const w = W[k * nChan + c];
      if (w === 0) continue;
      const o = k * nSrc;
      const g = c * nSrc;
      for (let j = 0; j < nSrc; j++) out[o + j] += w * G[g + j];
    }
  return out;
}

/** MNE's depth prior for a fixed-orientation forward (compute_depth_prior with limit_depth_chs=True,
 * limit=10): w_k = (min(1/‖g_k‖² / limit_k, 1))^exp. Returns the prior (= source variance before
 * scaling), not its square root. */
export function depthPrior(gain: GainMatrix, exp = 0.8, limit: number | null = 10): Float64Array {
  const { G, nChan, nSrc } = gain;
  const d = new Float64Array(nSrc);
  for (let c = 0; c < nChan; c++) {
    const o = c * nSrc;
    for (let j = 0; j < nSrc; j++) d[j] += G[o + j] * G[o + j];
  }
  let minPos = Infinity;
  for (let j = 0; j < nSrc; j++) if (d[j] > 0 && d[j] < minPos) minPos = d[j];
  const w = new Float64Array(nSrc);
  for (let j = 0; j < nSrc; j++) w[j] = 1 / (d[j] === 0 ? minPos : d[j]);
  if (limit !== null) {
    const ws = Float64Array.from(w).sort();
    const weightLimit = limit * limit;
    let lim = ws[ws.length - 1];
    if (ws[ws.length - 1] > weightLimit * ws[0]) {
      for (let i = 0; i < ws.length; i++)
        if (ws[i] > weightLimit * ws[0]) {
          lim = ws[i];
          break;
        }
    }
    for (let j = 0; j < nSrc; j++) w[j] = Math.min(w[j] / lim, 1);
  }
  for (let j = 0; j < nSrc; j++) w[j] = Math.pow(w[j], exp);
  return w;
}

export type MinNormMethod = 'MNE' | 'dSPM' | 'sLORETA' | 'eLORETA';

export interface MinNormOptions {
  /** Regularization λ² = 1/SNR² (MNE's lambda2). Default 1/9 (SNR = 3, for evoked data). */
  lambda2?: number;
  /** Depth-weighting exponent (MNE default 0.8); 0 or null for none. Ignored by eLORETA. */
  depth?: number | null;
  /** Depth-weighting limit (MNE default 10). */
  depthLimit?: number | null;
  /** Treat the data as average-referenced (default true). */
  avgRef?: boolean;
  /** Rank of the noise covariance (default nChan − 1 with avgRef, else nChan). */
  rank?: number;
  /** eLORETA convergence (MNE defaults eps = 1e-6, maxIter = 20). */
  eps?: number;
  maxIter?: number;
}

export interface LinearInverse {
  method: string;
  nSrc: number;
  nChan: number;
  /** nSrc × nChan, row-major, includes the whitener and (dSPM/sLORETA) the noise normalization:
   * estimate = K · data. */
  K: Float64Array;
  /** Source variance used (depth prior × scale, or the eLORETA weights). */
  sourceVar: Float64Array;
  /** dSPM/sLORETA: the factor by which the MNE estimate was divided (else null). */
  noiseNorm: Float64Array | null;
  /** Singular values of the whitened, weighted gain (descending, rank of them). */
  sing: Float64Array;
  lambda2: number;
  /** Apply to one data vector (nChan) → source estimate (nSrc). */
  apply(x: ArrayLike<number>): Float64Array;
  /** Apply to channel time series data[c][t] → estimate[s][t]. Use sparingly with nSrc ≈ 5000. */
  applyTimes(data: ArrayLike<number>[]): Float64Array[];
}

function finish(method: string, K: Float64Array, nSrc: number, nChan: number, sourceVar: Float64Array, noiseNorm: Float64Array | null, sing: Float64Array, lambda2: number): LinearInverse {
  return {
    method,
    nSrc,
    nChan,
    K,
    sourceVar,
    noiseNorm,
    sing,
    lambda2,
    apply: (x) => matvec(K, x, nSrc, nChan),
    applyTimes: (data) => applyKernelTimes(K, nSrc, nChan, data),
  };
}

/** estimate[s][t] = Σ_c K[s, c] data[c][t]. */
export function applyKernelTimes(K: ArrayLike<number>, nSrc: number, nChan: number, data: ArrayLike<number>[]): Float64Array[] {
  const nT = data[0].length;
  const out: Float64Array[] = [];
  for (let s = 0; s < nSrc; s++) {
    const row = new Float64Array(nT);
    for (let c = 0; c < nChan; c++) {
      const k = K[s * nChan + c];
      if (k === 0) continue;
      const d = data[c];
      for (let t = 0; t < nT; t++) row[t] += k * d[t];
    }
    out.push(row);
  }
  return out;
}

/**
 * Core of every Tikhonov-type linear inverse: given the whitened gain Gw (r × n) and a diagonal
 * source variance R, K = R Gwᵀ (Gw R Gwᵀ + λ² I)⁻¹ W, plus the pieces needed for noise
 * normalization: B = R^½ Gwᵀ U (n × r) and the eigenvalues s² of Gw R Gwᵀ.
 */
function tikhonov(Gw: Float64Array, r: number, n: number, R: Float64Array, wh: Whitener, lambda2: number) {
  // M = Gw R Gwᵀ (r × r)
  const M = new Float64Array(r * r);
  for (let a = 0; a < r; a++)
    for (let b = a; b < r; b++) {
      let s = 0;
      const oa = a * n;
      const ob = b * n;
      for (let j = 0; j < n; j++) s += Gw[oa + j] * R[j] * Gw[ob + j];
      M[a * r + b] = s;
      M[b * r + a] = s;
    }
  const { values, vectors: U } = eigSym(M, r);
  const s2 = new Float64Array(r);
  for (let k = 0; k < r; k++) s2[k] = Math.max(values[k], 0);
  // A = U diag(1/(s² + λ²)) Uᵀ W   (r × nChan)
  const nChan = wh.nChan;
  const UtW = new Float64Array(r * nChan); // Uᵀ W
  for (let k = 0; k < r; k++)
    for (let a = 0; a < r; a++) {
      const u = U[a * r + k];
      if (u === 0) continue;
      for (let c = 0; c < nChan; c++) UtW[k * nChan + c] += u * wh.W[a * nChan + c];
    }
  // Bfull = Gwᵀ U (n × r)
  const GtU = new Float64Array(n * r);
  for (let a = 0; a < r; a++)
    for (let k = 0; k < r; k++) {
      const u = U[a * r + k];
      if (u === 0) continue;
      const oa = a * n;
      for (let j = 0; j < n; j++) GtU[j * r + k] += Gw[oa + j] * u;
    }
  const inv = new Float64Array(r);
  for (let k = 0; k < r; k++) inv[k] = s2[k] > 0 ? 1 / (s2[k] + lambda2) : 0;
  // K = R GtU diag(inv) UtW
  const K = new Float64Array(n * nChan);
  const tmp = new Float64Array(r);
  for (let j = 0; j < n; j++) {
    for (let k = 0; k < r; k++) tmp[k] = R[j] * GtU[j * r + k] * inv[k];
    const o = j * nChan;
    for (let k = 0; k < r; k++) {
      const t = tmp[k];
      if (t === 0) continue;
      const ok = k * nChan;
      for (let c = 0; c < nChan; c++) K[o + c] += t * UtW[ok + c];
    }
  }
  return { K, GtU, s2, inv };
}

/** Build a minimum-norm-family inverse operator (fixed orientation). */
export function makeMinNorm(gain: GainMatrix, noiseCov: ArrayLike<number>, method: MinNormMethod, opts: MinNormOptions = {}): LinearInverse {
  const lambda2 = opts.lambda2 ?? 1 / 9;
  const avgRef = opts.avgRef ?? true;
  const { nChan, nSrc: n } = gain;
  const g: GainMatrix = avgRef ? { G: avgRefRows(gain.G, nChan, n), nChan, nSrc: n } : gain;
  const wh = makeWhitener(noiseCov, nChan, { avgRef, rank: opts.rank });
  const r = wh.rank;
  const Gw = whitenGain(wh, g);

  if (method === 'eLORETA') return eloreta(Gw, r, n, wh, lambda2, opts.eps ?? 1e-6, opts.maxIter ?? 20);

  const exp = opts.depth === undefined ? 0.8 : opts.depth;
  const R = exp ? depthPrior(g, exp, opts.depthLimit === undefined ? 10 : opts.depthLimit) : new Float64Array(n).fill(1);
  // Scale so that trace(Gw R Gwᵀ) = rank (MNE: "trace of G R Gᵀ equal to number of sensors").
  let tr = 0;
  for (let a = 0; a < r; a++) for (let j = 0; j < n; j++) tr += Gw[a * n + j] * Gw[a * n + j] * R[j];
  const scale = r / tr;
  for (let j = 0; j < n; j++) R[j] *= scale;

  const { K, GtU, s2, inv } = tikhonov(Gw, r, n, R, wh, lambda2);
  let noiseNorm: Float64Array | null = null;
  if (method === 'dSPM' || method === 'sLORETA') {
    noiseNorm = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      // MNE: ‖ √R_j · V_j · noise_weight ‖ with V_j = √R_j (Gwᵀ U)_j / s
      let acc = 0;
      for (let k = 0; k < r; k++) {
        if (!(s2[k] > 0)) continue;
        const b = GtU[j * r + k] * R[j]; // = √R_j · (√R_j Gwᵀ U)_j
        const wgt = method === 'dSPM' ? inv[k] : 1 / Math.sqrt(lambda2 * (s2[k] + lambda2));
        acc += (b * wgt) ** 2;
      }
      noiseNorm[j] = Math.sqrt(acc);
      const f = 1 / noiseNorm[j];
      for (let c = 0; c < nChan; c++) K[j * nChan + c] *= f;
    }
  }
  return finish(method, K, n, nChan, R, noiseNorm, Float64Array.from(s2, Math.sqrt), lambda2);
}

function eloreta(Gw: Float64Array, r: number, n: number, wh: Whitener, lambda2: number, eps: number, maxIter: number): LinearInverse {
  const R = new Float64Array(n).fill(1);
  const GRGt = () => {
    const M = new Float64Array(r * r);
    for (let a = 0; a < r; a++)
      for (let b = a; b < r; b++) {
        let s = 0;
        for (let j = 0; j < n; j++) s += Gw[a * n + j] * R[j] * Gw[b * n + j];
        M[a * r + b] = s;
        M[b * r + a] = s;
      }
    return M;
  };
  const normalize = () => {
    const M = GRGt();
    let tr = 0;
    for (let a = 0; a < r; a++) tr += M[a * r + a];
    const norm = tr / r;
    for (let i = 0; i < M.length; i++) M[i] /= norm;
    for (let j = 0; j < n; j++) R[j] /= norm;
    return M;
  };
  let M = normalize();
  const col = new Float64Array(r);
  for (let it = 0; it < maxIter; it++) {
    const { values, vectors: U } = eigSym(M, r);
    // N = U diag(1/(|s| + λ²)) Uᵀ
    const N = new Float64Array(r * r);
    for (let k = 0; k < r; k++) {
      const s = Math.abs(values[k]);
      const f = s > 0 ? 1 / (s + lambda2) : 0;
      for (let a = 0; a < r; a++) {
        const ua = U[a * r + k] * f;
        for (let b = 0; b < r; b++) N[a * r + b] += ua * U[b * r + k];
      }
    }
    const last = Float64Array.from(R);
    for (let j = 0; j < n; j++) {
      for (let a = 0; a < r; a++) col[a] = Gw[a * n + j];
      let q = 0;
      for (let a = 0; a < r; a++) {
        let s = 0;
        for (let b = 0; b < r; b++) s += N[a * r + b] * col[b];
        q += col[a] * s;
      }
      R[j] = 1 / Math.sqrt(q);
    }
    M = normalize();
    let dn = 0;
    let ln = 0;
    for (let j = 0; j < n; j++) {
      dn += (R[j] - last[j]) ** 2;
      ln += last[j] ** 2;
    }
    if (Math.sqrt(dn / ln) < eps) break;
  }
  normalize();
  const { K, s2 } = tikhonov(Gw, r, n, R, wh, lambda2);
  return finish('eLORETA', K, n, wh.nChan, R, null, Float64Array.from(s2, Math.sqrt), lambda2);
}

export interface LcmvOptions {
  /** Tikhonov loading as a fraction of the mean eigenvalue of the whitened data covariance
   * (MNE default 0.05). */
  reg?: number;
  /** 'unit-noise-gain' (MNE default, neural activity index-like, depth-unbiased) or 'unit-gain'. */
  weightNorm?: 'unit-noise-gain' | 'unit-gain';
  avgRef?: boolean;
  rank?: number;
}

/** LCMV beamformer (fixed orientation), as mne.beamformer.make_lcmv(…, pick_ori=None, depth=None).
 * The noise covariance is used only for whitening (pass an identity-like matrix to skip). */
export function makeLcmv(gain: GainMatrix, dataCov: ArrayLike<number>, noiseCov: ArrayLike<number>, opts: LcmvOptions = {}): LinearInverse {
  const reg = opts.reg ?? 0.05;
  const avgRef = opts.avgRef ?? true;
  const { nChan, nSrc: n } = gain;
  const g: GainMatrix = avgRef ? { G: avgRefRows(gain.G, nChan, n), nChan, nSrc: n } : gain;
  const wh = makeWhitener(noiseCov, nChan, { avgRef, rank: opts.rank });
  const r = wh.rank;
  const Gw = whitenGain(wh, g);
  // Whitened data covariance Cw = W Cd Wᵀ (r × r)
  const Cd = avgRef ? projectCov(dataCov, nChan) : dataCov;
  const WC = new Float64Array(r * nChan);
  for (let a = 0; a < r; a++)
    for (let c = 0; c < nChan; c++) {
      let s = 0;
      for (let d = 0; d < nChan; d++) s += wh.W[a * nChan + d] * Cd[d * nChan + c];
      WC[a * nChan + c] = s;
    }
  const Cw = new Float64Array(r * r);
  for (let a = 0; a < r; a++)
    for (let b = 0; b < r; b++) {
      let s = 0;
      for (let c = 0; c < nChan; c++) s += WC[a * nChan + c] * wh.W[b * nChan + c];
      Cw[a * r + b] = s;
    }
  // MNE's loading factor is reg × mean of the nChan singular values of the full-size whitened
  // covariance, which has one zero for the average reference: reg × trace / nChan.
  let tr = 0;
  for (let a = 0; a < r; a++) tr += Cw[a * r + a];
  const load = (reg * tr) / nChan;
  for (let a = 0; a < r; a++) Cw[a * r + a] += load;
  const { values, vectors: U } = eigSym(Cw, r);
  const Cinv = new Float64Array(r * r);
  for (let k = 0; k < r; k++) {
    const f = 1 / values[k];
    for (let a = 0; a < r; a++) {
      const ua = U[a * r + k] * f;
      for (let b = 0; b < r; b++) Cinv[a * r + b] += ua * U[b * r + k];
    }
  }
  const K = new Float64Array(n * nChan);
  const w = new Float64Array(r);
  const unitNoise = (opts.weightNorm ?? 'unit-noise-gain') === 'unit-noise-gain';
  for (let j = 0; j < n; j++) {
    let den = 0;
    let nn = 0;
    for (let a = 0; a < r; a++) {
      let s = 0;
      for (let b = 0; b < r; b++) s += Cinv[a * r + b] * Gw[b * n + j];
      w[a] = s;
      den += Gw[a * n + j] * s;
    }
    for (let a = 0; a < r; a++) {
      w[a] /= den; // unit gain: wᵀ g = 1
      nn += w[a] * w[a];
    }
    const f = unitNoise ? 1 / Math.sqrt(nn) : 1;
    const o = j * nChan;
    for (let a = 0; a < r; a++) {
      const wa = w[a] * f;
      for (let c = 0; c < nChan; c++) K[o + c] += wa * wh.W[a * nChan + c];
    }
  }
  return finish(unitNoise ? 'LCMV (unit-noise-gain)' : 'LCMV (unit-gain)', K, n, nChan, new Float64Array(n).fill(1), null, Float64Array.from(values, Math.sqrt), reg);
}

/** Source power from spatial filters: diag(K C Kᵀ) for a covariance C (nChan × nChan). */
export function filterPower(inv: LinearInverse, C: ArrayLike<number>): Float64Array {
  const { K, nSrc, nChan } = inv;
  const out = new Float64Array(nSrc);
  const tmp = new Float64Array(nChan);
  for (let j = 0; j < nSrc; j++) {
    const o = j * nChan;
    for (let c = 0; c < nChan; c++) {
      let s = 0;
      for (let d = 0; d < nChan; d++) s += C[c * nChan + d] * K[o + d];
      tmp[c] = s;
    }
    let p = 0;
    for (let c = 0; c < nChan; c++) p += K[o + c] * tmp[c];
    out[j] = p;
  }
  return out;
}

// --- Resolution analysis --------------------------------------------------------------------

/** Point-spread function of source j: column j of the resolution matrix K·G (nSrc values). */
export function psf(inv: LinearInverse, gain: GainMatrix, j: number): Float64Array {
  const { nChan, nSrc } = gain;
  const g = new Float64Array(nChan);
  for (let c = 0; c < nChan; c++) g[c] = gain.G[c * nSrc + j];
  return inv.apply(g);
}

/** Cross-talk function of estimate i: row i of K·G (nSrc values). */
export function ctf(inv: LinearInverse, gain: GainMatrix, i: number): Float64Array {
  const { nChan, nSrc } = gain;
  const out = new Float64Array(nSrc);
  const o = i * inv.nChan;
  for (let c = 0; c < nChan; c++) {
    const k = inv.K[o + c];
    if (k === 0) continue;
    const gc = c * nSrc;
    for (let j = 0; j < nSrc; j++) out[j] += k * gain.G[gc + j];
  }
  return out;
}

/** Peak localization error (metres): distance from source j to the peak of |f|. `pos` is nSrc × 3. */
export function peakLocalizationError(f: ArrayLike<number>, j: number, pos: ArrayLike<number>): number {
  let best = 0;
  let bi = 0;
  for (let i = 0; i < f.length; i++) {
    const a = Math.abs(f[i]);
    if (a > best) {
      best = a;
      bi = i;
    }
  }
  return Math.hypot(pos[3 * bi] - pos[3 * j], pos[3 * bi + 1] - pos[3 * j + 1], pos[3 * bi + 2] - pos[3 * j + 2]);
}

/** Spatial dispersion (metres): √(Σ d_ij² f_i² / Σ f_i²), the spread of f around source j
 * (Molins et al., 2008; Hauk et al., 2019). */
export function spatialDispersion(f: ArrayLike<number>, j: number, pos: ArrayLike<number>): number {
  let num = 0;
  let den = 0;
  const x = pos[3 * j];
  const y = pos[3 * j + 1];
  const z = pos[3 * j + 2];
  for (let i = 0; i < f.length; i++) {
    const w = f[i] * f[i];
    const d2 = (pos[3 * i] - x) ** 2 + (pos[3 * i + 1] - y) ** 2 + (pos[3 * i + 2] - z) ** 2;
    num += d2 * w;
    den += w;
  }
  return den > 0 ? Math.sqrt(num / den) : 0;
}

/** Relative amplitude of a PSF/CTF at its true location: |f_j| / max|f|. 1 = peak at the right place. */
export function relativeAmplitude(f: ArrayLike<number>, j: number): number {
  let m = 0;
  for (let i = 0; i < f.length; i++) m = Math.max(m, Math.abs(f[i]));
  return m > 0 ? Math.abs(f[j]) / m : 0;
}

/**
 * Resolution metrics for a set of sources (e.g. the 1284 ico-3 sources): PLE and SD of each PSF or
 * CTF, computed over all nSrc sources. Cost ≈ |sources| × nSrc × nChan; with 1284 × 5124 × 60 it
 * takes ~0.5 s, so precompute once per operator.
 */
export function resolutionMetrics(inv: LinearInverse, gain: GainMatrix, pos: ArrayLike<number>, sources: ArrayLike<number>, kind: 'psf' | 'ctf' = 'psf'): { ple: Float64Array; sd: Float64Array; amp: Float64Array } {
  const m = sources.length;
  const ple = new Float64Array(m);
  const sd = new Float64Array(m);
  const amp = new Float64Array(m);
  for (let k = 0; k < m; k++) {
    const j = sources[k];
    const f = kind === 'psf' ? psf(inv, gain, j) : ctf(inv, gain, j);
    ple[k] = peakLocalizationError(f, j, pos);
    sd[k] = spatialDispersion(f, j, pos);
    amp[k] = relativeAmplitude(f, j);
  }
  return { ple, sd, amp };
}
