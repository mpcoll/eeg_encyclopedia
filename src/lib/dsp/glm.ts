/**
 * Linear models for EEG: mass-univariate regression on epochs (regression ERPs, rERPs) and
 * time-expanded regression on continuous data (overlap correction, deconvolution).
 *
 * - `ols` fits Y = X·B + E by least squares for every column of Y (one column per channel × time
 *   point), with standard errors and t-values, as MNE-Python's `mne.stats.linear_regression`
 *   (which calls scipy.linalg.lstsq). Used by the mass-univariate GLM page.
 * - `factorColumns` builds dummy (cell-means), treatment or effect (sum, ±1) coded columns.
 * - `timeExpandedFit` builds the time-expanded ("stick" or FIR) design of `mne.stats.
 *   linear_regression_raw` (Smith & Kutas 2015b; Unfold, Ehinger & Dimigen 2019) and solves it
 *   with a Cholesky factorization of XᵀX, as MNE's default solver does. The design is never
 *   stored densely: each continuous sample (row) has at most a few non-zero entries, so XᵀX and
 *   Xᵀy are accumulated row by row.
 *
 * Matrices are Float64Array, row-major.
 */

/* ---------------------------------------------------------------------------------------------
 * Small dense linear algebra (p up to a few hundred)
 * ------------------------------------------------------------------------------------------- */

/** Cholesky factor (lower, row-major) of a symmetric positive-definite matrix, or null if a pivot
 * falls below `relTol` × the largest diagonal element (the matrix is singular to working
 * precision, e.g. a design whose columns are collinear). */
export function choleskyOrNull(A: ArrayLike<number>, n: number, relTol = 1e-10): { L: Float64Array; minPivotRatio: number } | null {
  let maxDiag = 0;
  for (let i = 0; i < n; i++) maxDiag = Math.max(maxDiag, A[i * n + i]);
  if (!(maxDiag > 0)) return null;
  const L = new Float64Array(n * n);
  let minPivot = Infinity;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      const li = i * n;
      const lj = j * n;
      for (let k = 0; k < j; k++) s -= L[li + k] * L[lj + k];
      if (i === j) {
        if (!(s > relTol * maxDiag)) return null;
        minPivot = Math.min(minPivot, s);
        L[li + i] = Math.sqrt(s);
      } else L[li + j] = s / L[lj + j];
    }
  }
  return { L, minPivotRatio: minPivot / maxDiag };
}

/** Solve L Lᵀ x = b in place for every column of B (n × m, row-major). */
export function cholSolveInPlace(L: Float64Array, n: number, B: Float64Array, m: number): Float64Array {
  for (let c = 0; c < m; c++) {
    for (let i = 0; i < n; i++) {
      let s = B[i * m + c];
      for (let k = 0; k < i; k++) s -= L[i * n + k] * B[k * m + c];
      B[i * m + c] = s / L[i * n + i];
    }
    for (let i = n - 1; i >= 0; i--) {
      let s = B[i * m + c];
      for (let k = i + 1; k < n; k++) s -= L[k * n + i] * B[k * m + c];
      B[i * m + c] = s / L[i * n + i];
    }
  }
  return B;
}

/** Inverse of a symmetric positive-definite matrix from its Cholesky factor. */
export function cholInverse(L: Float64Array, n: number): Float64Array {
  const I = new Float64Array(n * n);
  for (let i = 0; i < n; i++) I[i * n + i] = 1;
  return cholSolveInPlace(L, n, I, n);
}

/* ---------------------------------------------------------------------------------------------
 * Design matrices
 * ------------------------------------------------------------------------------------------- */

export type Coding = 'dummy' | 'treatment' | 'effect';

export interface DesignColumn {
  name: string;
  values: Float64Array;
}

/**
 * Columns coding a categorical factor.
 * - 'dummy': one indicator per level, no intercept (the betas are the cell means).
 * - 'treatment': an intercept plus an indicator for every level but the first (the reference):
 *   the intercept is the reference cell mean, each other beta a difference from it.
 * - 'effect' (sum or deviation coding): an intercept plus, for every level but the last,
 *   +1 for that level and −1 for the last. With two levels the intercept is the mean of the two
 *   cell means and the beta is half their difference.
 */
export function factorColumns(levels: ArrayLike<string>, order: string[], coding: Coding, factorName = ''): DesignColumn[] {
  const n = levels.length;
  const ind = (lev: string) => Float64Array.from({ length: n }, (_, i) => (levels[i] === lev ? 1 : 0));
  const pre = factorName ? `${factorName}:` : '';
  if (coding === 'dummy') return order.map((lev) => ({ name: `${pre}${lev}`, values: ind(lev) }));
  const cols: DesignColumn[] = [{ name: 'intercept', values: new Float64Array(n).fill(1) }];
  if (coding === 'treatment') {
    for (const lev of order.slice(1)) cols.push({ name: `${pre}${lev} − ${order[0]}`, values: ind(lev) });
  } else {
    const last = order[order.length - 1];
    for (const lev of order.slice(0, -1))
      cols.push({ name: `${pre}${lev} (effect)`, values: Float64Array.from({ length: n }, (_, i) => (levels[i] === lev ? 1 : levels[i] === last ? -1 : 0)) });
  }
  return cols;
}

/** Element-wise product of two columns (an interaction term). */
export function interaction(a: DesignColumn, b: DesignColumn): DesignColumn {
  return { name: `${a.name} × ${b.name}`, values: a.values.map((v, i) => v * b.values[i]) };
}

/** Subtract the mean (centering), optionally divide by a scale (e.g. 100 ms per unit). */
export function centered(name: string, x: ArrayLike<number>, scale = 1): DesignColumn {
  let m = 0;
  for (let i = 0; i < x.length; i++) m += x[i];
  m /= x.length;
  return { name, values: Float64Array.from({ length: x.length }, (_, i) => (x[i] - m) / scale) };
}

/** Stack columns into an n × p row-major matrix. */
export function toMatrix(cols: DesignColumn[]): { X: Float64Array; n: number; p: number; names: string[] } {
  const n = cols[0]?.values.length ?? 0;
  const p = cols.length;
  const X = new Float64Array(n * p);
  for (let j = 0; j < p; j++) for (let i = 0; i < n; i++) X[i * p + j] = cols[j].values[i];
  return { X, n, p, names: cols.map((c) => c.name) };
}

/** XᵀX (p × p) of an n × p row-major matrix. */
export function gram(X: ArrayLike<number>, n: number, p: number): Float64Array {
  const G = new Float64Array(p * p);
  for (let i = 0; i < n; i++)
    for (let a = 0; a < p; a++) {
      const xa = X[i * p + a];
      if (xa === 0) continue;
      for (let b = a; b < p; b++) G[a * p + b] += xa * X[i * p + b];
    }
  for (let a = 0; a < p; a++) for (let b = 0; b < a; b++) G[a * p + b] = G[b * p + a];
  return G;
}

/** Variance inflation factors: diag of the inverse correlation matrix of the non-constant columns. */
export function vif(X: ArrayLike<number>, n: number, p: number): number[] {
  const keep: number[] = [];
  const mean: number[] = [];
  const sd: number[] = [];
  for (let j = 0; j < p; j++) {
    let m = 0;
    for (let i = 0; i < n; i++) m += X[i * p + j];
    m /= n;
    let v = 0;
    for (let i = 0; i < n; i++) v += (X[i * p + j] - m) ** 2;
    if (v > 1e-12 * n) {
      keep.push(j);
      mean.push(m);
      sd.push(Math.sqrt(v));
    }
  }
  const q = keep.length;
  const R = new Float64Array(q * q);
  for (let a = 0; a < q; a++)
    for (let b = a; b < q; b++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += (X[i * p + keep[a]] - mean[a]) * (X[i * p + keep[b]] - mean[b]);
      R[a * q + b] = R[b * q + a] = s / (sd[a] * sd[b]);
    }
  const ch = choleskyOrNull(R, q, 1e-14);
  const out = new Array(p).fill(NaN);
  if (!ch) {
    keep.forEach((j) => (out[j] = Infinity));
    return out;
  }
  const inv = cholInverse(ch.L, q);
  keep.forEach((j, a) => (out[j] = inv[a * q + a]));
  return out;
}

/* ---------------------------------------------------------------------------------------------
 * Ordinary least squares on epochs (mass-univariate)
 * ------------------------------------------------------------------------------------------- */

export interface OlsResult {
  /** p × m, row-major: beta[j * m + k] for predictor j and target k. */
  beta: Float64Array;
  stderr: Float64Array;
  t: Float64Array;
  /** Residual sum of squares per target. */
  rss: Float64Array;
  df: number;
  p: number;
  m: number;
  names: string[];
  /** (XᵀX)⁻¹, p × p. */
  xtxInv: Float64Array;
}

/**
 * Least squares for every target: Y is n × m (rows = observations, e.g. trials; columns = targets,
 * e.g. time points). Equals `mne.stats.linear_regression` (beta, stderr = sqrt(rss/df · diag((XᵀX)⁻¹)),
 * t = beta/stderr) for a full-rank design. Throws if the design is rank deficient.
 */
export function ols(X: ArrayLike<number>, n: number, p: number, Y: ArrayLike<number>, m: number, names?: string[]): OlsResult {
  const G = gram(X, n, p);
  const ch = choleskyOrNull(G, p, 1e-13);
  if (!ch) throw new Error('ols: the design matrix is rank deficient (collinear columns)');
  const B = new Float64Array(p * m);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < p; j++) {
      const x = X[i * p + j];
      if (x === 0) continue;
      const bo = j * m;
      const yo = i * m;
      for (let k = 0; k < m; k++) B[bo + k] += x * Y[yo + k];
    }
  cholSolveInPlace(ch.L, p, B, m);
  const rss = new Float64Array(m);
  for (let i = 0; i < n; i++)
    for (let k = 0; k < m; k++) {
      let f = 0;
      for (let j = 0; j < p; j++) f += X[i * p + j] * B[j * m + k];
      rss[k] += (Y[i * m + k] - f) ** 2;
    }
  const df = n - p;
  const inv = cholInverse(ch.L, p);
  const se = new Float64Array(p * m);
  const t = new Float64Array(p * m);
  for (let j = 0; j < p; j++) {
    const u = Math.sqrt(inv[j * p + j]);
    for (let k = 0; k < m; k++) {
      se[j * m + k] = Math.sqrt(rss[k] / df) * u;
      t[j * m + k] = B[j * m + k] / se[j * m + k];
    }
  }
  return { beta: B, stderr: se, t, rss, df, p, m, names: names ?? Array.from({ length: p }, (_, j) => `x${j}`), xtxInv: inv };
}

/** Row j of a p × m result as a waveform. */
export function row(R: Float64Array, j: number, m: number): Float64Array {
  return R.slice(j * m, (j + 1) * m);
}

/** A contrast cᵀβ per target, with its standard error and t-value. */
export function contrast(fit: OlsResult, c: number[]): { est: Float64Array; se: Float64Array; t: Float64Array } {
  const { p, m, beta, rss, df, xtxInv } = fit;
  let v = 0;
  for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) v += c[a] * xtxInv[a * p + b] * c[b];
  const est = new Float64Array(m);
  const se = new Float64Array(m);
  const t = new Float64Array(m);
  for (let k = 0; k < m; k++) {
    for (let j = 0; j < p; j++) est[k] += c[j] * beta[j * m + k];
    se[k] = Math.sqrt((rss[k] / df) * v);
    t[k] = est[k] / se[k];
  }
  return { est, se, t };
}

/** Second level: one-sample t across participants of first-level waveforms (mean, SEM, t). */
export function secondLevel(waves: ArrayLike<number>[]): { mean: Float64Array; sem: Float64Array; t: Float64Array; df: number } {
  const n = waves.length;
  const T = waves[0].length;
  const mean = new Float64Array(T);
  const sem = new Float64Array(T);
  const t = new Float64Array(T);
  for (let k = 0; k < T; k++) {
    let s = 0;
    for (const w of waves) s += w[k];
    const mu = s / n;
    let v = 0;
    for (const w of waves) v += (w[k] - mu) ** 2;
    mean[k] = mu;
    sem[k] = Math.sqrt(v / (n - 1) / n);
    t[k] = mu / sem[k];
  }
  return { mean, sem, t, df: n - 1 };
}

/* ---------------------------------------------------------------------------------------------
 * Time-expanded regression on continuous data (overlap correction)
 * ------------------------------------------------------------------------------------------- */

export interface ExpandedPredictor {
  name: string;
  /** Event onsets, in samples from the start of the data. */
  onsets: ArrayLike<number>;
  /** Value of the predictor at each event (1 for a binary predictor; a covariate otherwise).
   * Events with value 0 are skipped, as in MNE. */
  values?: ArrayLike<number>;
  /** Time window of the response, in seconds (MNE: tmin, tmax; both ends included). */
  tmin: number;
  tmax: number;
}

export interface ExpandedFit {
  /** betas[predictor][channel] = response waveform, one value per lag. */
  betas: Float64Array[][];
  /** Lag times (s) of each predictor. */
  times: Float64Array[];
  names: string[];
  /** First lag (samples) and number of lags of each predictor. */
  lagStart: number[];
  nLags: number[];
  /** Rows (samples) used in the fit, and rows dropped as rejected. */
  nRows: number;
  nRejected: number;
  /** Smallest Cholesky pivot / largest diagonal of XᵀX (+ ridge): near 0 = barely identifiable. */
  minPivotRatio: number;
  /** true when XᵀX is singular and no ridge was given (the responses are not identifiable). */
  singular: boolean;
  /** With opts.diagnostics: per predictor, the mean over lags of diag((XᵀX)⁻¹) × number of events,
   * i.e. the noise variance of the estimate relative to a plain average of the same number of
   * non-overlapping epochs (1 = no cost; large = the overlap is hard to undo). */
  varianceInflation?: number[];
}

/**
 * Time-expanded least squares, matching `mne.stats.linear_regression_raw` (solver 'cholesky'):
 * for predictor q with window [tmin, tmax], lags run from round(tmin·sfreq) to round(tmax·sfreq)
 * inclusive; an event at sample s with value v puts v at row s + lag, column (q, lag). Only rows
 * where at least one predictor is non-zero are used, minus rows flagged in `reject`. The
 * solution b = (XᵀX + ridge·I)⁻¹ Xᵀy is computed for every channel of `data`.
 */
export function timeExpandedFit(
  data: ArrayLike<number>[],
  sfreq: number,
  predictors: ExpandedPredictor[],
  opts: { reject?: ArrayLike<boolean | number>; ridge?: number; diagnostics?: boolean } = {},
): ExpandedFit {
  const nS = data[0].length;
  const nCh = data.length;
  const lagStart: number[] = [];
  const nLags: number[] = [];
  const colOff: number[] = [];
  let p = 0;
  for (const pr of predictors) {
    const a = Math.round(pr.tmin * sfreq);
    const b = Math.round(pr.tmax * sfreq) + 1;
    lagStart.push(a);
    nLags.push(b - a);
    colOff.push(p);
    p += b - a;
  }
  // Entries per row: count, then fill (CSR).
  const counts = new Int32Array(nS + 1);
  predictors.forEach((pr, q) => {
    for (let e = 0; e < pr.onsets.length; e++) {
      const v = pr.values ? pr.values[e] : 1;
      if (v === 0) continue;
      const r0 = pr.onsets[e] + lagStart[q];
      for (let k = 0; k < nLags[q]; k++) {
        const r = r0 + k;
        if (r >= 0 && r < nS) counts[r + 1]++;
      }
    }
  });
  for (let i = 0; i < nS; i++) counts[i + 1] += counts[i];
  const nnz = counts[nS];
  const cols = new Int32Array(nnz);
  const vals = new Float64Array(nnz);
  const fill = counts.slice(0, nS);
  predictors.forEach((pr, q) => {
    for (let e = 0; e < pr.onsets.length; e++) {
      const v = pr.values ? pr.values[e] : 1;
      if (v === 0) continue;
      const r0 = pr.onsets[e] + lagStart[q];
      for (let k = 0; k < nLags[q]; k++) {
        const r = r0 + k;
        if (r >= 0 && r < nS) {
          const at = fill[r]++;
          cols[at] = colOff[q] + k;
          vals[at] = v;
        }
      }
    }
  });
  const G = new Float64Array(p * p);
  const XtY = new Float64Array(p * nCh);
  let nRows = 0;
  let nRejected = 0;
  for (let r = 0; r < nS; r++) {
    const a0 = counts[r];
    const a1 = counts[r + 1];
    if (a1 === a0) continue;
    if (opts.reject && opts.reject[r]) {
      nRejected++;
      continue;
    }
    nRows++;
    for (let a = a0; a < a1; a++) {
      const ca = cols[a];
      const va = vals[a];
      for (let b = a0; b < a1; b++) G[ca * p + cols[b]] += va * vals[b];
      for (let c = 0; c < nCh; c++) XtY[ca * nCh + c] += va * data[c][r];
    }
  }
  const ridge = opts.ridge ?? 0;
  if (ridge > 0) for (let j = 0; j < p; j++) G[j * p + j] += ridge;
  const ch = choleskyOrNull(G, p);
  const names = predictors.map((pr) => pr.name);
  const times = predictors.map((_, q) => Float64Array.from({ length: nLags[q] }, (_, k) => (lagStart[q] + k) / sfreq));
  if (!ch)
    return {
      betas: predictors.map((_, q) => data.map(() => new Float64Array(nLags[q]).fill(NaN))),
      times,
      names,
      lagStart,
      nLags,
      nRows,
      nRejected,
      minPivotRatio: 0,
      singular: true,
    };
  let varianceInflation: number[] | undefined;
  if (opts.diagnostics) {
    const inv = cholInverse(ch.L, p);
    varianceInflation = predictors.map((pr, q) => {
      let s = 0;
      for (let k = 0; k < nLags[q]; k++) s += inv[(colOff[q] + k) * p + colOff[q] + k];
      let nEv = 0;
      for (let e = 0; e < pr.onsets.length; e++) if ((pr.values ? pr.values[e] : 1) !== 0) nEv++;
      return (s / nLags[q]) * nEv;
    });
  }
  cholSolveInPlace(ch.L, p, XtY, nCh);
  const betas = predictors.map((_, q) => data.map((_, c) => Float64Array.from({ length: nLags[q] }, (_, k) => XtY[(colOff[q] + k) * nCh + c])));
  return { betas, times, names, lagStart, nLags, nRows, nRejected, minPivotRatio: ch.minPivotRatio, singular: false, varianceInflation };
}

/** Model prediction of a time-expanded fit (one channel): Σ over events of value × response. */
export function expandedPrediction(nS: number, predictors: ExpandedPredictor[], fit: ExpandedFit, channel = 0): Float64Array {
  const out = new Float64Array(nS);
  predictors.forEach((pr, q) => {
    const b = fit.betas[q][channel];
    for (let e = 0; e < pr.onsets.length; e++) {
      const v = pr.values ? pr.values[e] : 1;
      if (v === 0) continue;
      const r0 = pr.onsets[e] + fit.lagStart[q];
      for (let k = 0; k < fit.nLags[q]; k++) {
        const r = r0 + k;
        if (r >= 0 && r < nS) out[r] += v * b[k];
      }
    }
  });
  return out;
}

/**
 * Conventional epoch average of one channel: mean of y[s + lag] over events, lags from
 * round(tmin·sfreq) to round(tmax·sfreq). Epochs that leave the data or touch a rejected sample
 * are skipped. Optional baseline (seconds) subtracted from the result.
 */
export function epochAverage(
  y: ArrayLike<number>,
  onsets: ArrayLike<number>,
  sfreq: number,
  tmin: number,
  tmax: number,
  opts: { reject?: ArrayLike<boolean | number>; baseline?: [number, number] | null } = {},
): { mean: Float64Array; n: number; times: Float64Array } {
  const a = Math.round(tmin * sfreq);
  const L = Math.round(tmax * sfreq) - a + 1;
  const mean = new Float64Array(L);
  let n = 0;
  outer: for (let e = 0; e < onsets.length; e++) {
    const r0 = onsets[e] + a;
    if (r0 < 0 || r0 + L > y.length) continue;
    if (opts.reject) for (let k = 0; k < L; k++) if (opts.reject[r0 + k]) continue outer;
    for (let k = 0; k < L; k++) mean[k] += y[r0 + k];
    n++;
  }
  if (n > 0) for (let k = 0; k < L; k++) mean[k] /= n;
  const times = Float64Array.from({ length: L }, (_, k) => (a + k) / sfreq);
  if (opts.baseline) applyBaseline(mean, times, opts.baseline);
  return { mean, n, times };
}

/** Subtract the mean over [b0, b1] (seconds, inclusive) in place. */
export function applyBaseline(x: Float64Array, times: ArrayLike<number>, [b0, b1]: [number, number]): Float64Array {
  let s = 0;
  let c = 0;
  for (let k = 0; k < x.length; k++)
    if (times[k] >= b0 - 1e-9 && times[k] <= b1 + 1e-9) {
      s += x[k];
      c++;
    }
  if (c > 0) for (let k = 0; k < x.length; k++) x[k] -= s / c;
  return x;
}

/**
 * MNE's raw-data rejection for `linear_regression_raw`: consecutive windows of ceil(tstep·sfreq)
 * samples from the start (a trailing partial window is never rejected); a window is rejected when
 * the peak-to-peak range of any channel exceeds its threshold. Returns a per-sample mask.
 */
export function rejectSegments(channels: { data: ArrayLike<number>; threshold: number }[], sfreq: number, tstep = 1): Uint8Array {
  const nS = channels[0].data.length;
  const step = Math.ceil(tstep * sfreq);
  const mask = new Uint8Array(nS);
  for (let first = 0; first + step <= nS; first += step) {
    let bad = false;
    for (const ch of channels) {
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = first; i < first + step; i++) {
        const v = ch.data[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      if (hi - lo > ch.threshold) {
        bad = true;
        break;
      }
    }
    if (bad) mask.fill(1, first, first + step);
  }
  return mask;
}

/** Same rule from precomputed per-window peak-to-peak values (ptp[channel][window]). */
export function rejectFromPtp(ptp: ArrayLike<number>[], thresholds: number[], step: number, nS: number): Uint8Array {
  const mask = new Uint8Array(nS);
  const nW = ptp[0].length;
  for (let w = 0; w < nW; w++) {
    let bad = false;
    for (let c = 0; c < ptp.length; c++) if (ptp[c][w] > thresholds[c]) bad = true;
    if (bad) mask.fill(1, w * step, Math.min(nS, (w + 1) * step));
  }
  return mask;
}
