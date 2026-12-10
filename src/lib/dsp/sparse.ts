/**
 * Sparse inverse solvers for fixed-orientation leadfields, following MNE-Python 1.13:
 *
 * - MxNE (mixed-norm estimate, Gramfort et al. 2012): minimise ½‖M − G X‖²_F + α Σ_j ‖X_j‖₂, an
 *   L1 penalty across sources and L2 across time (L21), solved by block coordinate descent, then
 *   debiased (mne.inverse_sparse.mixed_norm with debias=True).
 * - Gamma-MAP (hierarchical Bayes, Wipf & Nagarajan 2009): one variance γ_j per source, estimated
 *   by MacKay updates; most γ go to zero (mne.inverse_sparse.gamma_map, update_mode=1).
 *
 * Both work on the whitened, depth-weighted gain as MNE does: whitener from the noise covariance
 * (average reference, rank n − 1), depth prior from the whitened gain (‖W g_j‖²)^−exp with no limit
 * (MNE's 'depth_sparse' defaults), and MxNE's α as a percentage of α_max = max_j ‖(G̃ᵀ M̃)_j‖₂.
 * Sizes are small (≤ 86 channels, a few thousand sources, tens of time points), so everything is
 * done with plain loops.
 */
import { avgRefRows, makeWhitener, type GainMatrix, type Whitener } from './inverse';
import { eigSym } from './linalg';

export interface SparseOptions {
  /** Depth weighting exponent (MNE default 0.8); 0 or null for none. */
  depth?: number | null;
  /** Average reference assumed (rank nChan − 1). Default true. */
  avgRef?: boolean;
  rank?: number;
}

export interface SparseResult {
  /** Indices (into the gain's sources) of the active sources. */
  active: number[];
  /** Source time courses of the active sources (nA·m with the site's leadfield), [k][t]. */
  X: Float64Array[];
  /** Full-length amplitude map: RMS over time of each source (0 where inactive). */
  rms: Float64Array;
  /** Sensor data predicted by the estimate (average-referenced), [c][t]. */
  fitted: Float64Array[];
  /** Explained variance of the whitened data (0..1). */
  explained: number;
  iterations: number;
  converged: boolean;
}

/** Whitened, depth-weighted gain, as MNE's _prepare_gain does for sparse solvers. */
export interface PreparedGain {
  wh: Whitener;
  /** r × nSrc, row-major: W G diag(sourceStd). */
  Gt: Float64Array;
  r: number;
  nSrc: number;
  nChan: number;
  /** Per-source scaling (√ depth prior); X_true = sourceStd · X_scaled. */
  sourceStd: Float64Array;
}

export function prepareGain(gain: GainMatrix, noiseCov: ArrayLike<number>, opts: SparseOptions = {}): PreparedGain {
  const avgRef = opts.avgRef ?? true;
  const { nChan, nSrc } = gain;
  const G = avgRef ? avgRefRows(gain.G, nChan, nSrc) : gain.G;
  const wh = makeWhitener(noiseCov, nChan, { avgRef, rank: opts.rank });
  const r = wh.rank;
  const Gt = new Float64Array(r * nSrc);
  for (let k = 0; k < r; k++)
    for (let c = 0; c < nChan; c++) {
      const w = wh.W[k * nChan + c];
      if (w === 0) continue;
      const o = k * nSrc;
      const g = c * nSrc;
      for (let j = 0; j < nSrc; j++) Gt[o + j] += w * G[g + j];
    }
  const exp = opts.depth === undefined ? 0.8 : opts.depth;
  const sourceStd = new Float64Array(nSrc).fill(1);
  if (exp) {
    const d = new Float64Array(nSrc);
    for (let k = 0; k < r; k++) for (let j = 0; j < nSrc; j++) d[j] += Gt[k * nSrc + j] ** 2;
    for (let j = 0; j < nSrc; j++) sourceStd[j] = d[j] > 0 ? Math.pow(d[j], -exp / 2) : 1;
    for (let k = 0; k < r; k++) for (let j = 0; j < nSrc; j++) Gt[k * nSrc + j] *= sourceStd[j];
  }
  return { wh, Gt, r, nSrc, nChan, sourceStd };
}

/** Whitened data W·M (r × nTimes), data given as [c][t]. */
function whitenData(wh: Whitener, data: ArrayLike<number>[], avgRef: boolean): Float64Array[] {
  const nChan = wh.nChan;
  const T = data[0].length;
  let D = data;
  if (avgRef) {
    D = data.map((row) => Float64Array.from(row as ArrayLike<number>));
    for (let t = 0; t < T; t++) {
      let s = 0;
      for (let c = 0; c < nChan; c++) s += D[c][t];
      s /= nChan;
      for (let c = 0; c < nChan; c++) (D[c] as Float64Array)[t] -= s;
    }
  }
  const out: Float64Array[] = [];
  for (let k = 0; k < wh.rank; k++) {
    const row = new Float64Array(T);
    for (let c = 0; c < nChan; c++) {
      const w = wh.W[k * nChan + c];
      if (w === 0) continue;
      const dc = D[c];
      for (let t = 0; t < T; t++) row[t] += w * dc[t];
    }
    out.push(row);
  }
  return out;
}

function finishResult(pg: PreparedGain, gain: GainMatrix, active: number[], Xs: Float64Array[], Mw: Float64Array[], avgRef: boolean, iterations: number, converged: boolean): SparseResult {
  const { nSrc, nChan } = pg;
  const T = Mw[0].length;
  // Explained variance of the whitened data, with the scaled gain and scaled amplitudes.
  let tot = 0;
  let res = 0;
  for (let k = 0; k < pg.r; k++)
    for (let t = 0; t < T; t++) {
      let f = 0;
      for (let a = 0; a < active.length; a++) f += pg.Gt[k * nSrc + active[a]] * Xs[a][t];
      tot += Mw[k][t] ** 2;
      res += (Mw[k][t] - f) ** 2;
    }
  const X = Xs.map((row, a) => row.map((v) => v * pg.sourceStd[active[a]]));
  const rms = new Float64Array(nSrc);
  X.forEach((row, a) => {
    let s = 0;
    for (let t = 0; t < T; t++) s += row[t] * row[t];
    rms[active[a]] = Math.sqrt(s / T);
  });
  const G = avgRef ? avgRefRows(gain.G, nChan, nSrc) : gain.G;
  const fitted: Float64Array[] = [];
  for (let c = 0; c < nChan; c++) {
    const row = new Float64Array(T);
    for (let a = 0; a < active.length; a++) {
      const g = G[c * nSrc + active[a]];
      for (let t = 0; t < T; t++) row[t] += g * X[a][t];
    }
    fitted.push(row);
  }
  return { active, X, rms, fitted, explained: tot > 0 ? 1 - res / tot : 0, iterations, converged };
}

export interface MxneOptions extends SparseOptions {
  /** Regularisation in percent of α_max (MNE's scale: 0–100). */
  alpha: number;
  maxIter?: number;
  /** Stop when the duality gap < tol · ‖M̃‖²_F (MNE's convention, default 1e-4). */
  tol?: number;
  /** Debias amplitudes (MNE default true). */
  debias?: boolean;
}

/**
 * MxNE with fixed orientation. Data [c][t] in µV (any number of time points; one is fine, and is
 * then an L1 / LASSO problem).
 */
export function mxne(gain: GainMatrix, noiseCov: ArrayLike<number>, data: ArrayLike<number>[], opts: MxneOptions): SparseResult {
  const avgRef = opts.avgRef ?? true;
  const pg = prepareGain(gain, noiseCov, opts);
  const Mw = whitenData(pg.wh, data, avgRef);
  return mxnePrepared(pg, gain, Mw, opts, avgRef);
}

/** MxNE on an already prepared gain and whitened data (reuse across α values). */
export function mxnePrepared(pg: PreparedGain, gain: GainMatrix, Mw: Float64Array[], opts: MxneOptions, avgRef = true): SparseResult {
  const { r, nSrc } = pg;
  const T = Mw[0].length;
  const maxIter = opts.maxIter ?? 2000;
  // α_max: largest ‖(G̃ᵀ M̃)_j‖₂; MNE divides the gain by α_max/100 so that α is in percent.
  const GtM = new Float64Array(nSrc * T);
  for (let k = 0; k < r; k++)
    for (let j = 0; j < nSrc; j++) {
      const g = pg.Gt[k * nSrc + j];
      if (g === 0) continue;
      for (let t = 0; t < T; t++) GtM[j * T + t] += g * Mw[k][t];
    }
  let amax = 0;
  for (let j = 0; j < nSrc; j++) {
    let s = 0;
    for (let t = 0; t < T; t++) s += GtM[j * T + t] ** 2;
    amax = Math.max(amax, Math.sqrt(s));
  }
  const scale = amax * 0.01;
  const Gs = pg.Gt.map((v) => v / scale); // r × nSrc
  const alpha = opts.alpha;
  let sumSq = 0;
  for (let k = 0; k < r; k++) for (let t = 0; t < T; t++) sumSq += Mw[k][t] ** 2;
  const tol = (opts.tol ?? 1e-4) * sumSq;

  // Block coordinate descent (MNE's _bcd), column-major copies for speed.
  const col = new Float64Array(nSrc * r);
  const L = new Float64Array(nSrc);
  for (let j = 0; j < nSrc; j++) {
    let s = 0;
    for (let k = 0; k < r; k++) {
      const v = Gs[k * nSrc + j];
      col[j * r + k] = v;
      s += v * v;
    }
    L[j] = s;
  }
  const X = new Float64Array(nSrc * T);
  const R = new Float64Array(r * T); // residual M − G X, row-major r × T
  for (let k = 0; k < r; k++) R.set(Mw[k], k * T);
  const tmp = new Float64Array(T);
  let it = 0;
  let converged = false;
  for (it = 0; it < maxIter; it++) {
    for (let j = 0; j < nSrc; j++) {
      if (L[j] === 0) continue;
      const cj = j * r;
      const xo = j * T;
      // tmp = X_j + G_jᵀ R / L_j
      for (let t = 0; t < T; t++) tmp[t] = 0;
      for (let k = 0; k < r; k++) {
        const g = col[cj + k];
        const ro = k * T;
        for (let t = 0; t < T; t++) tmp[t] += g * R[ro + t];
      }
      let nrm = 0;
      for (let t = 0; t < T; t++) {
        tmp[t] = X[xo + t] + tmp[t] / L[j];
        nrm += tmp[t] * tmp[t];
      }
      nrm = Math.sqrt(nrm);
      const shrink = nrm > 0 ? Math.max(1 - alpha / (L[j] * nrm), 0) : 0;
      let changed = false;
      for (let t = 0; t < T; t++) {
        const nx = tmp[t] * shrink;
        const dx = nx - X[xo + t];
        if (dx !== 0) {
          changed = true;
          X[xo + t] = nx;
          tmp[t] = dx;
        } else tmp[t] = 0;
      }
      if (changed)
        for (let k = 0; k < r; k++) {
          const g = col[cj + k];
          if (g === 0) continue;
          const ro = k * T;
          for (let t = 0; t < T; t++) R[ro + t] -= g * tmp[t];
        }
    }
    if (it % 5 === 4 || it === maxIter - 1) {
      // Duality gap (MNE's dgap_l21): primal − dual with the scaled residual as dual point.
      let pobj = 0;
      for (let i = 0; i < r * T; i++) pobj += 0.5 * R[i] * R[i];
      let l21 = 0;
      let dualNorm = 0;
      for (let j = 0; j < nSrc; j++) {
        let sx = 0;
        let sg = 0;
        for (let t = 0; t < T; t++) {
          sx += X[j * T + t] ** 2;
          let g = 0;
          for (let k = 0; k < r; k++) g += col[j * r + k] * R[k * T + t];
          sg += g * g;
        }
        l21 += Math.sqrt(sx);
        dualNorm = Math.max(dualNorm, Math.sqrt(sg));
      }
      pobj += alpha * l21;
      const sc = Math.min(1, alpha / (dualNorm || 1));
      let dobj = 0;
      for (let k = 0; k < r; k++)
        for (let t = 0; t < T; t++) {
          const v = sc * R[k * T + t];
          dobj += -0.5 * v * v + v * Mw[k][t];
        }
      if (pobj - dobj < tol) {
        converged = true;
        break;
      }
    }
  }
  const active: number[] = [];
  for (let j = 0; j < nSrc; j++) {
    let s = 0;
    for (let t = 0; t < T; t++) s += X[j * T + t] ** 2;
    if (s > 0) active.push(j);
  }
  let Xs = active.map((j) => X.slice(j * T, (j + 1) * T));
  if ((opts.debias ?? true) && active.length) {
    const D = debiasWeights(Mw, active.map((j) => col.subarray(j * r, (j + 1) * r)), Xs, r, T);
    Xs = Xs.map((row, a) => row.map((v) => v * D[a]));
  }
  // Undo the α_max scaling: amplitudes on the depth-weighted gain Gt.
  Xs = Xs.map((row) => row.map((v) => v / scale));
  return finishResult(pg, gain, active, Xs, Mw, avgRef, it + 1, converged);
}

/**
 * MNE's compute_bias: min ½‖M − G D X‖² over diagonal D ≥ 1, by FISTA with MNE's step size
 * (1.1 × the largest singular value of kron(X Xᵀ, Gᵀ G)) and stopping rule (max |ΔD| < 1e-6, at most
 * 1000 iterations), so that the debiased amplitudes match MNE's rather than the exact optimum.
 */
function debiasWeights(M: Float64Array[], cols: Float64Array[], X: Float64Array[], r: number, T: number): Float64Array {
  const n = cols.length;
  // ∇ = −(b − Q d) with Q_ab = (g_a·g_b)(x_a·x_b), b_a = g_aᵀ M x_a.
  const Q = new Float64Array(n * n);
  const GG = new Float64Array(n * n);
  const XX = new Float64Array(n * n);
  const b = new Float64Array(n);
  for (let a = 0; a < n; a++) {
    const Mx = new Float64Array(r);
    for (let k = 0; k < r; k++) {
      let s = 0;
      for (let t = 0; t < T; t++) s += M[k][t] * X[a][t];
      Mx[k] = s;
    }
    let s = 0;
    for (let k = 0; k < r; k++) s += cols[a][k] * Mx[k];
    b[a] = s;
    for (let c = 0; c <= a; c++) {
      let gg = 0;
      for (let k = 0; k < r; k++) gg += cols[a][k] * cols[c][k];
      let xx = 0;
      for (let t = 0; t < T; t++) xx += X[a][t] * X[c][t];
      GG[a * n + c] = GG[c * n + a] = gg;
      XX[a * n + c] = XX[c * n + a] = xx;
      Q[a * n + c] = Q[c * n + a] = gg * xx;
    }
  }
  const lip = 1.1 * eigSym(GG, n).values[0] * eigSym(XX, n).values[0];
  const d = new Float64Array(n).fill(1);
  if (!(lip > 0)) return d;
  let y = Float64Array.from(d);
  let tk = 1;
  for (let iter = 0; iter < 1000; iter++) {
    const d0 = Float64Array.from(d);
    for (let a = 0; a < n; a++) {
      let g = b[a];
      for (let c = 0; c < n; c++) g -= Q[a * n + c] * y[c];
      d[a] = Math.max(1, y[a] + g / lip);
    }
    const t0 = tk;
    tk = 0.5 * (1 + Math.sqrt(1 + 4 * tk * tk));
    const dt = (t0 - 1) / tk;
    let diff = 0;
    y = new Float64Array(n);
    for (let a = 0; a < n; a++) {
      y[a] = d[a] + dt * (d[a] - d0[a]);
      diff = Math.max(diff, Math.abs(d[a] - d0[a]));
    }
    if (diff < 1e-6) break;
  }
  return d;
}

export interface GammaMapOptions extends SparseOptions {
  /** Noise variance in whitened units (MNE's alpha; 1 means the noise covariance is right). */
  alpha: number;
  maxIter?: number;
  tol?: number;
  /** Starting variances (one per source), default 1. */
  gammas?: ArrayLike<number>;
}

/** Gamma-MAP with fixed orientation (MNE's _gamma_map_opt, MacKay updates). */
export function gammaMap(gain: GainMatrix, noiseCov: ArrayLike<number>, data: ArrayLike<number>[], opts: GammaMapOptions): SparseResult & { gammas: Float64Array } {
  const avgRef = opts.avgRef ?? true;
  const pg = prepareGain(gain, noiseCov, opts);
  const Mw = whitenData(pg.wh, data, avgRef);
  const { r, nSrc } = pg;
  const T = Mw[0].length;
  const maxIter = opts.maxIter ?? 10000;
  const tol = opts.tol ?? 1e-6;
  const eps = 2.220446049250313e-16;
  // Normalisations as in MNE: M by √‖M Mᵀ‖_F, G by its ∞-norm (max row abs sum).
  const MMt = new Float64Array(r * r);
  for (let a = 0; a < r; a++)
    for (let b2 = 0; b2 <= a; b2++) {
      let s = 0;
      for (let t = 0; t < T; t++) s += Mw[a][t] * Mw[b2][t];
      MMt[a * r + b2] = MMt[b2 * r + a] = s;
    }
  let mn = 0;
  for (let i = 0; i < r * r; i++) mn += MMt[i] ** 2;
  mn = Math.sqrt(mn);
  const Mn = Mw.map((row) => row.map((v) => v / Math.sqrt(mn)));
  const alpha = opts.alpha / mn;
  let gn = 0;
  for (let k = 0; k < r; k++) {
    let s = 0;
    for (let j = 0; j < nSrc; j++) s += Math.abs(pg.Gt[k * nSrc + j]);
    gn = Math.max(gn, s);
  }
  let active = Array.from({ length: nSrc }, (_, j) => j);
  let gam = opts.gammas ? Float64Array.from(opts.gammas) : new Float64Array(nSrc).fill(1);
  let colsAll = active.map((j) => {
    const c = new Float64Array(r);
    for (let k = 0; k < r; k++) c[k] = pg.Gt[k * nSrc + j] / gn;
    return c;
  });
  let gOld = new Float64Array(nSrc);
  gOld.set(gam);
  let A: Float64Array[] = [];
  let it = 0;
  let converged = false;
  for (it = 0; it < maxIter; it++) {
    // Prune zero (or NaN) variances.
    const keep: number[] = [];
    for (let a = 0; a < active.length; a++) if (!Number.isNaN(gam[a]) && Math.abs(gam[a]) > eps) keep.push(a);
    if (keep.length < active.length) {
      active = keep.map((a) => active[a]);
      gam = Float64Array.from(keep.map((a) => gam[a]));
      colsAll = keep.map((a) => colsAll[a]);
    }
    const n = active.length;
    // CM = G Γ Gᵀ + α I, inverted by eigendecomposition (symmetric positive definite).
    const CM = new Float64Array(r * r);
    for (let a = 0; a < n; a++) {
      const g = colsAll[a];
      const ga = gam[a];
      for (let p = 0; p < r; p++) {
        const v = ga * g[p];
        if (v === 0) continue;
        for (let q = 0; q <= p; q++) CM[p * r + q] += v * g[q];
      }
    }
    for (let p = 0; p < r; p++) {
      for (let q = 0; q < p; q++) CM[q * r + p] = CM[p * r + q];
      CM[p * r + p] += alpha;
    }
    const CMinv = invSPD(CM, r, eps);
    const newG = new Float64Array(n);
    A = [];
    for (let a = 0; a < n; a++) {
      const g = colsAll[a];
      const cg = new Float64Array(r); // CMinv g
      for (let p = 0; p < r; p++) {
        let s = 0;
        for (let q = 0; q < r; q++) s += CMinv[p * r + q] * g[q];
        cg[p] = s;
      }
      const at = new Float64Array(T);
      for (let p = 0; p < r; p++) {
        const c = cg[p];
        for (let t = 0; t < T; t++) at[t] += c * Mn[p][t];
      }
      A.push(at);
      let ms = 0;
      for (let t = 0; t < T; t++) ms += at[t] * at[t];
      ms /= T;
      let den = 0;
      for (let p = 0; p < r; p++) den += g[p] * cg[p];
      const numer = gam[a] * gam[a] * ms;
      const denom = gam[a] * den;
      newG[a] = numer / Math.max(denom, eps);
    }
    gam = newG;
    const full = new Float64Array(nSrc);
    for (let a = 0; a < n; a++) full[active[a]] = gam[a];
    let num = 0;
    let dn = 0;
    for (let j = 0; j < nSrc; j++) {
      num += Math.abs(full[j] - gOld[j]);
      dn += Math.abs(gOld[j]);
    }
    gOld = full;
    if (num / dn < tol || n === 0) {
      converged = true;
      break;
    }
  }
  const nConst = Math.sqrt(mn) / gn;
  const Xs = A.map((at, a) => at.map((v) => v * nConst * gam[a]));
  const res = finishResult(pg, gain, active, Xs, Mw, avgRef, it + 1, converged);
  return { ...res, gammas: gOld };
}

function invSPD(C: Float64Array, n: number, eps: number): Float64Array {
  // Jacobi-free: Cholesky with a fallback to a tiny diagonal load (C is SPD by construction).
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = C[i * n + j];
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      if (i === j) L[i * n + i] = Math.sqrt(Math.max(s, eps));
      else L[i * n + j] = s / L[j * n + j];
    }
  // inv(L)
  const Li = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    Li[i * n + i] = 1 / L[i * n + i];
    for (let j = 0; j < i; j++) {
      let s = 0;
      for (let k = j; k < i; k++) s -= L[i * n + k] * Li[k * n + j];
      Li[i * n + j] = s / L[i * n + i];
    }
  }
  // C⁻¹ = Liᵀ Li
  const out = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = 0;
      for (let k = i; k < n; k++) s += Li[k * n + i] * Li[k * n + j];
      out[i * n + j] = out[j * n + i] = s;
    }
  return out;
}
