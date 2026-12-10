/**
 * Temporal response functions (TRFs): regularized linear regression between a continuous stimulus
 * and the EEG over a range of time lags, as in the mTRF-Toolbox (Crosse et al., 2016) and its Python
 * port mTRFpy (package `mtrf`). Conventions follow mTRFpy exactly, so the numbers can be checked
 * against it (src/lib/dsp/__tests__/trf.test.ts):
 *
 * - lags in samples are floor(tmin·fs) … ceil(tmax·fs); the lagged design matrix is zero-padded and
 *   has a leading column of ones (the bias), then one column per lag and input variable
 *   (column 1 + lagIndex·nVar + variable);
 * - forward model (direction 1): stimulus → each EEG channel; backward model (direction −1): EEG
 *   channels → stimulus, with lags −tmax … −tmin (the EEG after the stimulus reconstructs it);
 * - weights w = (Cxx + λ·fs·M)⁻¹ Cxy · fs, where Cxx, Cxy are the mean over training trials of XᵀX
 *   and XᵀY and M is the identity with the bias left unregularized; predictions are X·w / fs;
 * - accuracy is Pearson's r between prediction and data, per trial, averaged over test trials (and
 *   over output channels).
 */
import { cholesky } from './linalg';

export type Direction = 1 | -1;

/** One trial: stimulus features and EEG channels, each an array of samples (same length). */
export interface TrfTrial {
  stimulus: Float64Array[];
  response: Float64Array[];
}

/** Lags in samples, as mTRFpy's lags_idx. */
export function lagsIdx(tmin: number, tmax: number, fs: number): number[] {
  const out: number[] = [];
  const a = Math.floor(tmin * fs + 1e-9);
  const b = Math.ceil(tmax * fs - 1e-9);
  for (let l = a; l <= b; l++) out.push(l);
  return out;
}

/** Inputs (x) and outputs (y) for a direction, and the lags to use for that direction. */
export function xyFor(trial: TrfTrial, direction: Direction): { x: Float64Array[]; y: Float64Array[] } {
  return direction === 1 ? { x: trial.stimulus, y: trial.response } : { x: trial.response, y: trial.stimulus };
}

export function lagsFor(tmin: number, tmax: number, fs: number, direction: Direction): number[] {
  return direction === 1 ? lagsIdx(tmin, tmax, fs) : lagsIdx(-tmax, -tmin, fs);
}

/** Zero-padded lagged design matrix with a bias column (row-major n × p). */
export function lagMatrix(x: Float64Array[], lags: number[]): { X: Float64Array; n: number; p: number } {
  const nVar = x.length;
  const n = x[0].length;
  const p = 1 + nVar * lags.length;
  const X = new Float64Array(n * p);
  for (let t = 0; t < n; t++) X[t * p] = 1;
  lags.forEach((lag, li) => {
    for (let v = 0; v < nVar; v++) {
      const col = 1 + li * nVar + v;
      const xv = x[v];
      for (let t = 0; t < n; t++) {
        const s = t - lag;
        if (s >= 0 && s < n) X[t * p + col] = xv[s];
      }
    }
  });
  return { X, n, p };
}

/**
 * XᵀX and XᵀY of one trial without forming X, using the Toeplitz structure of lagged signals
 * (exact, including the zero-padded edges). Returns row-major p×p and p×nOut matrices.
 */
export function trialCov(x: Float64Array[], y: Float64Array[], lags: number[]): { xx: Float64Array; xy: Float64Array; p: number } {
  const nVar = x.length;
  const n = x[0].length;
  const L = lags.length;
  const p = 1 + nVar * L;
  const nOut = y.length;
  const xx = new Float64Array(p * p);
  const xy = new Float64Array(p * nOut);
  const minL = Math.min(...lags);
  const maxL = Math.max(...lags);
  const D = maxL - minL; // largest lag difference
  // full cross-products c[u][v][d + D] = sum_s x_u[s] x_v[s + d], s and s + d inside [0, n)
  const cross: Float64Array[][] = [];
  for (let u = 0; u < nVar; u++) {
    cross.push([]);
    for (let v = 0; v < nVar; v++) {
      const c = new Float64Array(2 * D + 1);
      const xu = x[u];
      const xv = x[v];
      for (let d = -D; d <= D; d++) {
        let s0 = Math.max(0, -d);
        const s1 = Math.min(n, n - d);
        let acc = 0;
        for (let s = s0; s < s1; s++) acc += xu[s] * xv[s + d];
        c[d + D] = acc;
        s0 = 0;
      }
      cross[u].push(c);
    }
  }
  // sums of x over its whole length, for the bias row
  const sums = x.map((xv) => xv.reduce((a, b) => a + b, 0));
  xx[0] = n;
  for (let a = 0; a < L; a++) {
    const la = lags[a];
    for (let u = 0; u < nVar; u++) {
      const i = 1 + a * nVar + u;
      // bias × lagged x_u: sum over t of x_u[t - la] with t - la in [0, n) and t in [0, n)
      let sb = sums[u];
      const xu = x[u];
      if (la > 0) for (let s = n - la; s < n; s++) sb -= xu[s];
      else if (la < 0) for (let s = 0; s < -la; s++) sb -= xu[s];
      xx[i] = sb;
      xx[i * p] = sb;
      for (let b = a; b < L; b++) {
        const lb = lags[b];
        for (let v = 0; v < nVar; v++) {
          const j = 1 + b * nVar + v;
          if (j < i) continue;
          // sum over t of x_u[t - la] x_v[t - lb]; s = t - la, d = la - lb
          const d = la - lb;
          let acc = cross[u][v][d + D];
          // remove s outside t = s + la in [0, n): s in [-la, n - la)
          const xv = x[v];
          const lo = -la;
          const hi = n - la;
          // s ranges actually summed in cross: [max(0, -d), min(n, n - d)); subtract those outside [lo, hi)
          const c0 = Math.max(0, -d);
          const c1 = Math.min(n, n - d);
          for (let s = c0; s < Math.min(c1, lo); s++) acc -= xu[s] * xv[s + d];
          for (let s = Math.max(c0, hi); s < c1; s++) acc -= xu[s] * xv[s + d];
          xx[i * p + j] = acc;
          xx[j * p + i] = acc;
        }
      }
    }
  }
  for (let k = 0; k < nOut; k++) {
    const yk = y[k];
    let s = 0;
    for (let t = 0; t < n; t++) s += yk[t];
    xy[k] = s;
  }
  for (let a = 0; a < L; a++) {
    const la = lags[a];
    for (let u = 0; u < nVar; u++) {
      const i = 1 + a * nVar + u;
      const xu = x[u];
      const t0 = Math.max(0, la);
      const t1 = Math.min(n, n + la);
      for (let k = 0; k < nOut; k++) {
        const yk = y[k];
        let acc = 0;
        for (let t = t0; t < t1; t++) acc += xu[t - la] * yk[t];
        xy[i * nOut + k] = acc;
      }
    }
  }
  return { xx, xy, p };
}

/** Solve (A + λ·fs·M) W = B for W (p×nOut), M = identity without the bias, then multiply by fs. */
export function ridgeSolve(xx: Float64Array, xy: Float64Array, p: number, nOut: number, lambda: number, fs: number): Float64Array {
  const A = Float64Array.from(xx);
  for (let i = 1; i < p; i++) A[i * p + i] += lambda * fs;
  const Lc = cholesky(A, p);
  const W = new Float64Array(p * nOut);
  const z = new Float64Array(p);
  for (let k = 0; k < nOut; k++) {
    for (let i = 0; i < p; i++) {
      let s = xy[i * nOut + k];
      for (let j = 0; j < i; j++) s -= Lc[i * p + j] * z[j];
      z[i] = s / Lc[i * p + i];
    }
    for (let i = p - 1; i >= 0; i--) {
      let s = z[i];
      for (let j = i + 1; j < p; j++) s -= Lc[j * p + i] * W[j * nOut + k];
      W[i * nOut + k] = s / Lc[i * p + i];
    }
  }
  for (let i = 0; i < W.length; i++) W[i] *= fs;
  return W;
}

/** Prediction X·w/fs for each output (arrays of samples). */
export function predict(x: Float64Array[], lags: number[], W: Float64Array, nOut: number, fs: number): Float64Array[] {
  const nVar = x.length;
  const n = x[0].length;
  const out: Float64Array[] = [];
  for (let k = 0; k < nOut; k++) {
    const yk = new Float64Array(n).fill(W[k] / fs);
    lags.forEach((lag, li) => {
      for (let v = 0; v < nVar; v++) {
        const w = W[(1 + li * nVar + v) * nOut + k] / fs;
        if (w === 0) continue;
        const xv = x[v];
        const t0 = Math.max(0, lag);
        const t1 = Math.min(n, n + lag);
        for (let t = t0; t < t1; t++) yk[t] += w * xv[t - lag];
      }
    });
    out.push(yk);
  }
  return out;
}

/** Pearson's r (population formula, as mTRFpy). */
export function pearson(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = a.length;
  let ma = 0;
  let mb = 0;
  for (let i = 0; i < n; i++) {
    ma += a[i];
    mb += b[i];
  }
  ma /= n;
  mb /= n;
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - ma;
    const db = b[i] - mb;
    sab += da * db;
    saa += da * da;
    sbb += db * db;
  }
  return saa > 0 && sbb > 0 ? sab / Math.sqrt(saa * sbb) : 0;
}

/** Per-trial covariance matrices, computed once and reused across folds and λ values. */
export interface TrfCovs {
  direction: Direction;
  lags: number[];
  fs: number;
  p: number;
  nOut: number;
  nVar: number;
  xx: Float64Array[];
  xy: Float64Array[];
  /** Per trial: Σy² of each output and the number of samples (for scoring from covariances). */
  yy: Float64Array[];
  n: number[];
}

export function trfCovs(trials: TrfTrial[], tmin: number, tmax: number, fs: number, direction: Direction): TrfCovs {
  const lags = lagsFor(tmin, tmax, fs, direction);
  const xx: Float64Array[] = [];
  const xy: Float64Array[] = [];
  const yy: Float64Array[] = [];
  const ns: number[] = [];
  let p = 0;
  let nOut = 0;
  let nVar = 0;
  for (const tr of trials) {
    const { x, y } = xyFor(tr, direction);
    const c = trialCov(x, y, lags);
    xx.push(c.xx);
    xy.push(c.xy);
    yy.push(Float64Array.from(y, (v) => v.reduce((a, b) => a + b * b, 0)));
    ns.push(y[0].length);
    p = c.p;
    nOut = y.length;
    nVar = x.length;
  }
  return { direction, lags, fs, p, nOut, nVar, xx, xy, yy, n: ns };
}

/** Weights from the mean covariance of the given trials. */
export function fitFromCovs(c: TrfCovs, idx: number[], lambda: number): Float64Array {
  const { p, nOut } = c;
  const xx = new Float64Array(p * p);
  const xy = new Float64Array(p * nOut);
  for (const i of idx) {
    const a = c.xx[i];
    const b = c.xy[i];
    for (let k = 0; k < a.length; k++) xx[k] += a[k] / idx.length;
    for (let k = 0; k < b.length; k++) xy[k] += b[k] / idx.length;
  }
  return ridgeSolve(xx, xy, p, nOut, lambda, c.fs);
}

/** Mean r over the given test trials and over outputs, by predicting each trial. */
export function scoreTrialsDirect(c: TrfCovs, trials: TrfTrial[], idx: number[], W: Float64Array): number {
  let s = 0;
  for (const i of idx) {
    const { x, y } = xyFor(trials[i], c.direction);
    const pred = predict(x, c.lags, W, c.nOut, c.fs);
    let r = 0;
    for (let k = 0; k < c.nOut; k++) r += pearson(y[k], pred[k]);
    s += r / c.nOut;
  }
  return s / idx.length;
}

/**
 * Pearson's r of one trial's prediction X·w/fs with its data, from that trial's covariances only:
 * Σŷ = (XᵀX)₀·w/fs (the bias row holds the column sums), Σŷ² = wᵀXᵀXw/fs², Σyŷ = (XᵀY)ᵀw/fs,
 * Σy = (XᵀY)₀. Equal to predicting the trial and correlating (scoreTrialsDirect), much faster.
 */
export function trialR(c: TrfCovs, i: number, W: Float64Array): Float64Array {
  const { p, nOut, fs } = c;
  const xx = c.xx[i];
  const xy = c.xy[i];
  const n = c.n[i];
  const out = new Float64Array(nOut);
  const v = new Float64Array(p);
  for (let k = 0; k < nOut; k++) {
    for (let a = 0; a < p; a++) {
      let acc = 0;
      for (let b = 0; b < p; b++) acc += xx[a * p + b] * W[b * nOut + k];
      v[a] = acc / fs;
    }
    let sp = 0;
    let spp = 0;
    let syp = 0;
    for (let a = 0; a < p; a++) {
      const w = W[a * nOut + k] / fs;
      spp += w * v[a];
      syp += w * xy[a * nOut + k];
    }
    sp = v[0];
    const sy = xy[k];
    const cov = syp - (sy * sp) / n;
    const vy = c.yy[i][k] - (sy * sy) / n;
    const vp = spp - (sp * sp) / n;
    out[k] = vy > 0 && vp > 0 ? cov / Math.sqrt(vy * vp) : 0;
  }
  return out;
}

/** Mean r over the given test trials and over outputs. */
export function scoreTrials(c: TrfCovs, _trials: TrfTrial[], idx: number[], W: Float64Array): number {
  let s = 0;
  for (const i of idx) s += trialR(c, i, W).reduce((a, b) => a + b, 0) / c.nOut;
  return s / idx.length;
}

function sumCovs(c: TrfCovs, idx: number[]): { xx: Float64Array; xy: Float64Array } {
  const xx = new Float64Array(c.p * c.p);
  const xy = new Float64Array(c.p * c.nOut);
  for (const i of idx) {
    const a = c.xx[i];
    const b = c.xy[i];
    for (let k = 0; k < a.length; k++) xx[k] += a[k];
    for (let k = 0; k < b.length; k++) xy[k] += b[k];
  }
  return { xx, xy };
}

/** Leave-one-trial-out cross-validated r for each λ (as mTRFpy's train with k = −1). */
export function crossvalCurve(c: TrfCovs, trials: TrfTrial[], lambdas: number[], idx?: number[]): number[] {
  const all = idx ?? trials.map((_, i) => i);
  const tot = sumCovs(c, all);
  const m = all.length - 1;
  const out = new Array(lambdas.length).fill(0);
  for (const test of all) {
    // mean covariance of the other trials = (sum of all − this trial) / (n − 1)
    const xx = Float64Array.from(tot.xx, (v, k) => (v - c.xx[test][k]) / m);
    const xy = Float64Array.from(tot.xy, (v, k) => (v - c.xy[test][k]) / m);
    lambdas.forEach((lambda, j) => {
      const W = ridgeSolve(xx, xy, c.p, c.nOut, lambda, c.fs);
      out[j] += scoreTrials(c, trials, [test], W) / all.length;
    });
  }
  return out;
}

/**
 * Nested cross-validation: for each held-out trial, choose λ by leave-one-out on the remaining
 * trials only, then test once. Returns the mean test r and the λ chosen in each outer fold.
 */
export function nestedCrossval(c: TrfCovs, trials: TrfTrial[], lambdas: number[]): { r: number; perTrial: number[]; chosen: number[] } {
  const all = trials.map((_, i) => i);
  const perTrial: number[] = [];
  const chosen: number[] = [];
  for (const test of all) {
    const train = all.filter((i) => i !== test);
    const curve = crossvalCurve(c, trials, lambdas, train);
    let best = 0;
    for (let i = 1; i < curve.length; i++) if (curve[i] > curve[best]) best = i;
    const W = fitFromCovs(c, train, lambdas[best]);
    perTrial.push(scoreTrials(c, trials, [test], W));
    chosen.push(lambdas[best]);
  }
  return { r: perTrial.reduce((a, b) => a + b, 0) / perTrial.length, perTrial, chosen };
}

/** Weights reshaped as w[variable][lag][output] (bias dropped). */
export function weightsByLag(W: Float64Array, nVar: number, nLags: number, nOut: number): Float64Array[][] {
  const out: Float64Array[][] = [];
  for (let v = 0; v < nVar; v++) {
    const rows: Float64Array[] = [];
    for (let l = 0; l < nLags; l++) {
      const r = new Float64Array(nOut);
      for (let k = 0; k < nOut; k++) r[k] = W[(1 + l * nVar + v) * nOut + k];
      rows.push(r);
    }
    out.push(rows);
  }
  return out;
}

/**
 * Haufe et al. (2014) transformation of a backward model into forward 'patterns', as mTRFpy's
 * to_forward: for each lag, pattern = Σ_EEG · w_lag / var(reconstruction), with Σ_EEG = Σ over
 * trials of RᵀR (channels × channels) and var = Σ ŝᵀŝ. Lags are returned in forward order
 * (stimulus → EEG, i.e. sign-flipped and reversed), as pattern[channel][lag], for one stimulus
 * feature (feature 0).
 */
export function haufePatterns(c: TrfCovs, trials: TrfTrial[], W: Float64Array): { lagsMs: number[]; pattern: Float64Array[] } {
  if (c.direction !== -1) throw new Error('haufePatterns needs a backward model');
  const nCh = c.nVar;
  const C = new Float64Array(nCh * nCh);
  let vs = 0;
  for (const tr of trials) {
    const R = tr.response;
    const n = R[0].length;
    for (let a = 0; a < nCh; a++)
      for (let b = a; b < nCh; b++) {
        let s = 0;
        const ra = R[a];
        const rb = R[b];
        for (let t = 0; t < n; t++) s += ra[t] * rb[t];
        C[a * nCh + b] += s;
        if (b !== a) C[b * nCh + a] += s;
      }
    const pred = predict(R, c.lags, W, c.nOut, c.fs)[0];
    for (let t = 0; t < n; t++) vs += pred[t] * pred[t];
  }
  const L = c.lags.length;
  const pattern: Float64Array[] = Array.from({ length: nCh }, () => new Float64Array(L));
  for (let l = 0; l < L; l++) {
    // forward order: lag index reversed
    const lf = L - 1 - l;
    for (let a = 0; a < nCh; a++) {
      let s = 0;
      for (let b = 0; b < nCh; b++) s += C[a * nCh + b] * W[(1 + l * nCh + b) * c.nOut];
      pattern[a][lf] = s / vs;
    }
  }
  const lagsMs = c.lags.map((l) => (-l / c.fs) * 1000).reverse();
  return { lagsMs, pattern };
}

/**
 * Haufe et al. (2014) patterns of a backward model using the full lagged covariance: for the
 * decoder ŝ = X·w (X the lagged EEG of the given trials), A = Cov(X)·w / Var(ŝ), so each lag's
 * pattern also accounts for the EEG's autocorrelation across lags (mTRFpy's to_forward, in
 * haufePatterns, uses the zero-lag channel covariance at every lag instead). Covariances are taken
 * about the mean over all samples of the given trials. Lags in forward order, pattern[channel][lag].
 */
export function haufePatternsFull(c: TrfCovs, idx: number[], W: Float64Array): { lagsMs: number[]; pattern: Float64Array[] } {
  if (c.direction !== -1) throw new Error('haufePatternsFull needs a backward model');
  const { p } = c;
  const S = sumCovs(c, idx).xx;
  const N = idx.reduce((a, i) => a + c.n[i], 0);
  // covariance about the mean: S_ab − s_a s_b / N, with s = bias row (column sums)
  const cov = new Float64Array((p - 1) * (p - 1));
  for (let a = 1; a < p; a++) for (let b = 1; b < p; b++) cov[(a - 1) * (p - 1) + (b - 1)] = (S[a * p + b] - (S[a] * S[b]) / N) / N;
  const w = Array.from({ length: p - 1 }, (_, a) => W[(a + 1) * c.nOut] / c.fs);
  const cw = new Float64Array(p - 1);
  let vs = 0;
  for (let a = 0; a < p - 1; a++) {
    let s = 0;
    for (let b = 0; b < p - 1; b++) s += cov[a * (p - 1) + b] * w[b];
    cw[a] = s;
    vs += w[a] * s;
  }
  const L = c.lags.length;
  const nCh = c.nVar;
  const pattern: Float64Array[] = Array.from({ length: nCh }, () => new Float64Array(L));
  for (let l = 0; l < L; l++) for (let ch = 0; ch < nCh; ch++) pattern[ch][L - 1 - l] = cw[l * nCh + ch] / vs;
  return { lagsMs: c.lags.map((l) => (-l / c.fs) * 1000).reverse(), pattern };
}

/** Log-spaced λ grid 10^a … 10^b with n values. */
export function lambdaGrid(a: number, b: number, n: number): number[] {
  return Array.from({ length: n }, (_, i) => 10 ** (a + ((b - a) * i) / (n - 1)));
}
