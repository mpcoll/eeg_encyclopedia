/**
 * Directed connectivity from multivariate autoregressive (MVAR) models: least-squares fitting
 * pooled over epochs, model-order selection (AIC/BIC, as statsmodels' VAR.select_order),
 * time-domain Granger causality (Geweke, pairwise or conditional), bivariate spectral Granger
 * causality (Geweke 1982, in the form of Ding, Chen & Bressler 2006), partial directed coherence
 * (Baccalá & Sameshima 2001), the directed transfer function (Kamiński & Blinowska 1991) and
 * time-reversed Granger causality (Haufe et al. 2013).
 *
 * Conventions: channel order as given; matrices are row-major n×n with element [i*n + j] meaning
 * "from j to i" (target i, source j). A[k][i*n + j] is the weight of channel j at lag k+1 in the
 * equation of channel i: x_i(t) = Σ_k Σ_j A[k][i,j] x_j(t−k−1) + e_i(t). No intercept: data are
 * demeaned per epoch and channel unless told otherwise.
 */

export interface VarModel {
  /** Number of channels. */
  n: number;
  /** Model order (number of lags). */
  p: number;
  /** Lag matrices A_1..A_p, each n×n row-major ([target*n + source]). */
  A: Float64Array[];
  /** Residual covariance, maximum-likelihood normalization (sum of squares / number of rows). */
  sigma: Float64Array;
  /** Number of residual rows (time points used, summed over epochs). */
  nObs: number;
}

/** Epochs as [epoch][channel][time]; a single continuous recording is one epoch. */
export type Epochs = ArrayLike<ArrayLike<number>>[];

function demeanEpochs(epochs: Epochs, picks: number[]): Float64Array[][] {
  return epochs.map((ep) =>
    picks.map((c) => {
      const x = ep[c];
      let m = 0;
      for (let t = 0; t < x.length; t++) m += x[t];
      m /= x.length;
      const out = new Float64Array(x.length);
      for (let t = 0; t < x.length; t++) out[t] = x[t] - m;
      return out;
    }),
  );
}

function asArrays(epochs: Epochs, picks: number[]): Float64Array[][] {
  return epochs.map((ep) => picks.map((c) => Float64Array.from(ep[c])));
}

/** Solve the symmetric positive definite system M X = B (M m×m, B m×r, row-major) by Cholesky. */
function solveSpd(M: Float64Array, B: Float64Array, m: number, r: number): Float64Array {
  const L = new Float64Array(m * m);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j <= i; j++) {
      let s = M[i * m + j];
      for (let k = 0; k < j; k++) s -= L[i * m + k] * L[j * m + k];
      if (i === j) {
        if (s <= 0) throw new Error('VAR fit: the normal equations are singular (too few samples or collinear channels)');
        L[i * m + i] = Math.sqrt(s);
      } else L[i * m + j] = s / L[j * m + j];
    }
  }
  const X = new Float64Array(m * r);
  for (let c = 0; c < r; c++) {
    const y = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      let s = B[i * r + c];
      for (let k = 0; k < i; k++) s -= L[i * m + k] * y[k];
      y[i] = s / L[i * m + i];
    }
    for (let i = m - 1; i >= 0; i--) {
      let s = y[i];
      for (let k = i + 1; k < m; k++) s -= L[k * m + i] * X[k * r + c];
      X[i * r + c] = s / L[i * m + i];
    }
  }
  return X;
}

/**
 * Least-squares VAR(p) fit pooled over epochs. `offset` (≥ p) is the first time index used as a
 * response in every epoch (default p); select it equal to the largest order compared so that
 * all models are fitted to the same samples, as statsmodels does in select_order.
 */
export function fitVarArrays(data: Float64Array[][], p: number, offset = p): VarModel {
  const n = data[0].length;
  if (p === 0) {
    const sigma = new Float64Array(n * n);
    let nObs = 0;
    for (const ep of data) {
      const T = ep[0].length;
      for (let t = offset; t < T; t++) {
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) sigma[i * n + j] += ep[i][t] * ep[j][t];
        nObs++;
      }
    }
    for (let k = 0; k < n * n; k++) sigma[k] /= nObs;
    return { n, p, A: [], sigma, nObs };
  }
  const m = n * p; // regressors: lag 1 channels 0..n-1, lag 2 ..., as statsmodels
  const XtX = new Float64Array(m * m);
  const XtY = new Float64Array(m * n);
  const row = new Float64Array(m);
  let nObs = 0;
  for (const ep of data) {
    const T = ep[0].length;
    for (let t = offset; t < T; t++) {
      for (let k = 0; k < p; k++) for (let j = 0; j < n; j++) row[k * n + j] = ep[j][t - k - 1];
      for (let a = 0; a < m; a++) {
        const ra = row[a];
        if (ra === 0) continue;
        for (let b = a; b < m; b++) XtX[a * m + b] += ra * row[b];
        for (let i = 0; i < n; i++) XtY[a * n + i] += ra * ep[i][t];
      }
      nObs++;
    }
  }
  for (let a = 0; a < m; a++) for (let b = 0; b < a; b++) XtX[a * m + b] = XtX[b * m + a];
  const B = solveSpd(XtX, XtY, m, n); // m×n: coefficient of regressor a in equation i
  const A: Float64Array[] = [];
  for (let k = 0; k < p; k++) {
    const Ak = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) Ak[i * n + j] = B[(k * n + j) * n + i];
    A.push(Ak);
  }
  // Residual covariance
  const sigma = new Float64Array(n * n);
  const e = new Float64Array(n);
  for (const ep of data) {
    const T = ep[0].length;
    for (let t = offset; t < T; t++) {
      for (let i = 0; i < n; i++) {
        let s = ep[i][t];
        for (let k = 0; k < p; k++) {
          const Ak = A[k];
          for (let j = 0; j < n; j++) s -= Ak[i * n + j] * ep[j][t - k - 1];
        }
        e[i] = s;
      }
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) sigma[i * n + j] += e[i] * e[j];
    }
  }
  for (let k = 0; k < n * n; k++) sigma[k] /= nObs;
  return { n, p, A, sigma, nObs };
}

/** VAR(p) fit of the chosen channels (default all), demeaned per epoch and channel. */
export function fitVar(epochs: Epochs, p: number, opts: { picks?: number[]; demean?: boolean; offset?: number } = {}): VarModel {
  const picks = opts.picks ?? Array.from({ length: epochs[0].length }, (_, i) => i);
  const data = opts.demean === false ? asArrays(epochs, picks) : demeanEpochs(epochs, picks);
  return fitVarArrays(data, p, opts.offset ?? p);
}

function logDet(S: Float64Array, n: number): number {
  // Cholesky log-determinant (S symmetric positive definite)
  const L = new Float64Array(n * n);
  let ld = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = S[i * n + j];
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      if (i === j) {
        L[i * n + i] = Math.sqrt(Math.max(s, 1e-300));
        ld += 2 * Math.log(L[i * n + i]);
      } else L[i * n + j] = s / L[j * n + j];
    }
  }
  return ld;
}

export interface OrderSelection {
  orders: number[];
  aic: number[];
  bic: number[];
  /** Orders minimizing AIC and BIC. */
  pAic: number;
  pBic: number;
}

/**
 * Information criteria for orders 0..maxP, all fitted to the same samples (from maxP on), as
 * statsmodels' VAR(data).select_order(maxP, trend='n'): log det Σ̂ + penalty · p n² / N.
 */
export function selectOrder(epochs: Epochs, maxP: number, opts: { picks?: number[]; minP?: number } = {}): OrderSelection {
  const picks = opts.picks ?? Array.from({ length: epochs[0].length }, (_, i) => i);
  const data = demeanEpochs(epochs, picks);
  const n = picks.length;
  const orders: number[] = [];
  const aic: number[] = [];
  const bic: number[] = [];
  for (let p = opts.minP ?? 0; p <= maxP; p++) {
    const mdl = fitVarArrays(data, p, maxP);
    const ld = logDet(mdl.sigma, n);
    const k = p * n * n;
    orders.push(p);
    aic.push(ld + (2 / mdl.nObs) * k);
    bic.push(ld + (Math.log(mdl.nObs) / mdl.nObs) * k);
  }
  const argmin = (v: number[]) => orders[v.indexOf(Math.min(...v))];
  return { orders, aic, bic, pAic: argmin(aic), pBic: argmin(bic) };
}

/**
 * Simulate a VAR process: x(t) = Σ_k A_k x(t−k) + e(t), e ~ N(0, Σ). `noise` is the covariance
 * (n×n) or one standard deviation per channel. `randn` draws standard normal numbers.
 */
export function simulateVar(A: ArrayLike<number>[], noise: ArrayLike<number>, nTimes: number, randn: () => number, burn = 500): Float64Array[] {
  const p = A.length;
  const n = p > 0 ? Math.round(Math.sqrt(A[0].length)) : noise.length;
  const L = new Float64Array(n * n);
  if (noise.length === n * n && n > 1) {
    for (let i = 0; i < n; i++)
      for (let j = 0; j <= i; j++) {
        let s = noise[i * n + j];
        for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
        L[i * n + j] = i === j ? Math.sqrt(Math.max(s, 0)) : s / (L[j * n + j] || 1);
      }
  } else {
    for (let i = 0; i < n; i++) L[i * n + i] = noise[i];
  }
  const total = nTimes + burn;
  const x = Array.from({ length: n }, () => new Float64Array(total));
  const z = new Float64Array(n);
  for (let t = 0; t < total; t++) {
    for (let i = 0; i < n; i++) z[i] = randn();
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j <= i; j++) s += L[i * n + j] * z[j];
      for (let k = 0; k < p; k++) {
        if (t - k - 1 < 0) break;
        const Ak = A[k];
        for (let j = 0; j < n; j++) s += Ak[i * n + j] * x[j][t - k - 1];
      }
      x[i][t] = s;
    }
  }
  return x.map((r) => r.slice(burn));
}

/**
 * Time-domain Granger causality from `source` to `target` (Geweke): ln(σ²_reduced / σ²_full),
 * where the full model contains target, source and (if conditional) all other channels, and the
 * reduced model omits the source. Both are fitted by least squares to the same samples.
 */
export function grangerTime(epochs: Epochs, p: number, target: number, source: number, opts: { conditional?: boolean; picks?: number[] } = {}): number {
  const all = opts.picks ?? Array.from({ length: epochs[0].length }, (_, i) => i);
  const others = opts.conditional === false ? [] : all.filter((c) => c !== target && c !== source);
  const fullPicks = [target, source, ...others];
  const data = demeanEpochs(epochs, fullPicks);
  const full = fitVarArrays(data, p);
  const red = fitVarArrays(
    data.map((ep) => [ep[0], ...ep.slice(2)]),
    p,
  );
  return Math.log(red.sigma[0] / full.sigma[0]);
}

/** Matrix of Granger causalities, [target*n + source] (diagonal 0). */
export function grangerMatrix(epochs: Epochs, p: number, opts: { conditional?: boolean; picks?: number[] } = {}): Float64Array {
  const picks = opts.picks ?? Array.from({ length: epochs[0].length }, (_, i) => i);
  const n = picks.length;
  const G = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) if (i !== j) G[i * n + j] = grangerTime(epochs, p, picks[i], picks[j], { conditional: opts.conditional, picks });
  return G;
}

/** Copy of the epochs with time reversed. */
export function timeReverse(epochs: Epochs): Float64Array[][] {
  return epochs.map((ep) => Array.from({ length: ep.length }, (_, c) => Float64Array.from(ep[c]).reverse()));
}

export interface TrgcResult {
  /** GC source→target and target→source on the original data. */
  forward: number;
  backward: number;
  /** Net GC (forward − backward) on the original and on the time-reversed data. */
  net: number;
  netReversed: number;
  /** Time-reversed GC score: net − netReversed (Haufe et al. 2013). */
  score: number;
  /** The conservative criterion: net and netReversed have opposite signs. */
  consistent: boolean;
}

/** Time-reversed Granger causality for one pair (Haufe et al. 2013; Winkler et al. 2016). */
export function trgc(epochs: Epochs, p: number, target: number, source: number, opts: { conditional?: boolean; picks?: number[] } = {}): TrgcResult {
  const forward = grangerTime(epochs, p, target, source, opts);
  const backward = grangerTime(epochs, p, source, target, opts);
  const rev = timeReverse(epochs);
  const rf = grangerTime(rev, p, target, source, opts);
  const rb = grangerTime(rev, p, source, target, opts);
  const net = forward - backward;
  const netReversed = rf - rb;
  return { forward, backward, net, netReversed, score: net - netReversed, consistent: Math.sign(net) !== Math.sign(netReversed) && net !== 0 };
}

/* ---------------------------------------------------------------- frequency domain */

/** Complex n×n matrix as separate parts. */
export interface CMat {
  re: Float64Array;
  im: Float64Array;
}

/** Ā(f) = I − Σ_k A_k e^{−i 2π f k / sfreq}. */
export function abar(model: VarModel, f: number, sfreq: number): CMat {
  const { n, p, A } = model;
  const re = new Float64Array(n * n);
  const im = new Float64Array(n * n);
  for (let i = 0; i < n; i++) re[i * n + i] = 1;
  for (let k = 0; k < p; k++) {
    const w = (-2 * Math.PI * f * (k + 1)) / sfreq;
    const c = Math.cos(w);
    const s = Math.sin(w);
    for (let a = 0; a < n * n; a++) {
      re[a] -= A[k][a] * c;
      im[a] -= A[k][a] * s;
    }
  }
  return { re, im };
}

/** Inverse of a small complex matrix (Gauss–Jordan with partial pivoting). */
export function cinv(M: CMat, n: number): CMat {
  const ar = Float64Array.from(M.re);
  const ai = Float64Array.from(M.im);
  const br = new Float64Array(n * n);
  const bi = new Float64Array(n * n);
  for (let i = 0; i < n; i++) br[i * n + i] = 1;
  for (let col = 0; col < n; col++) {
    let piv = col;
    let best = -1;
    for (let r = col; r < n; r++) {
      const mag = ar[r * n + col] ** 2 + ai[r * n + col] ** 2;
      if (mag > best) {
        best = mag;
        piv = r;
      }
    }
    if (piv !== col)
      for (let c = 0; c < n; c++) {
        for (const arr of [ar, ai, br, bi]) {
          const t = arr[col * n + c];
          arr[col * n + c] = arr[piv * n + c];
          arr[piv * n + c] = t;
        }
      }
    const pr = ar[col * n + col];
    const pi = ai[col * n + col];
    const d = pr * pr + pi * pi;
    const ir = pr / d;
    const ii = -pi / d;
    for (let c = 0; c < n; c++) {
      let xr = ar[col * n + c];
      let xi = ai[col * n + c];
      ar[col * n + c] = xr * ir - xi * ii;
      ai[col * n + c] = xr * ii + xi * ir;
      xr = br[col * n + c];
      xi = bi[col * n + c];
      br[col * n + c] = xr * ir - xi * ii;
      bi[col * n + c] = xr * ii + xi * ir;
    }
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const fr = ar[r * n + col];
      const fi = ai[r * n + col];
      if (fr === 0 && fi === 0) continue;
      for (let c = 0; c < n; c++) {
        ar[r * n + c] -= fr * ar[col * n + c] - fi * ai[col * n + c];
        ai[r * n + c] -= fr * ai[col * n + c] + fi * ar[col * n + c];
        br[r * n + c] -= fr * br[col * n + c] - fi * bi[col * n + c];
        bi[r * n + c] -= fr * bi[col * n + c] + fi * br[col * n + c];
      }
    }
  }
  return { re: br, im: bi };
}

/** Transfer function H(f) = Ā(f)⁻¹. */
export function transferFunction(model: VarModel, f: number, sfreq: number): CMat {
  return cinv(abar(model, f, sfreq), model.n);
}

/** Spectral matrix S(f) = H Σ Hᴴ (up to a constant factor). */
export function spectralMatrix(model: VarModel, f: number, sfreq: number): CMat {
  const { n, sigma } = model;
  const H = transferFunction(model, f, sfreq);
  // T = H Σ
  const tr = new Float64Array(n * n);
  const ti = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      let sr = 0;
      let si = 0;
      for (let k = 0; k < n; k++) {
        sr += H.re[i * n + k] * sigma[k * n + j];
        si += H.im[i * n + k] * sigma[k * n + j];
      }
      tr[i * n + j] = sr;
      ti[i * n + j] = si;
    }
  const re = new Float64Array(n * n);
  const im = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      let sr = 0;
      let si = 0;
      for (let k = 0; k < n; k++) {
        // T[i,k] * conj(H[j,k])
        const hr = H.re[j * n + k];
        const hi = -H.im[j * n + k];
        sr += tr[i * n + k] * hr - ti[i * n + k] * hi;
        si += tr[i * n + k] * hi + ti[i * n + k] * hr;
      }
      re[i * n + j] = sr;
      im[i * n + j] = si;
    }
  return { re, im };
}

/**
 * Partial directed coherence (Baccalá & Sameshima 2001) at each frequency:
 * π_ij(f) = |Ā_ij(f)| / √(Σ_m |Ā_mj(f)|²), normalized over the targets of source j (outflow).
 * Returns one n×n matrix per frequency, [target*n + source]; the diagonal is included.
 */
export function pdc(model: VarModel, freqs: ArrayLike<number>, sfreq: number): Float64Array[] {
  const { n } = model;
  return Array.from(freqs, (f) => {
    const Ab = abar(model, f, sfreq);
    const out = new Float64Array(n * n);
    for (let j = 0; j < n; j++) {
      let den = 0;
      for (let m = 0; m < n; m++) den += Ab.re[m * n + j] ** 2 + Ab.im[m * n + j] ** 2;
      den = Math.sqrt(den) || 1;
      for (let i = 0; i < n; i++) out[i * n + j] = Math.hypot(Ab.re[i * n + j], Ab.im[i * n + j]) / den;
    }
    return out;
  });
}

/**
 * Directed transfer function (Kamiński & Blinowska 1991): γ_ij(f) = |H_ij(f)| / √(Σ_m |H_im(f)|²),
 * normalized over the sources reaching target i (inflow). [target*n + source] per frequency.
 */
export function dtf(model: VarModel, freqs: ArrayLike<number>, sfreq: number): Float64Array[] {
  const { n } = model;
  return Array.from(freqs, (f) => {
    const H = transferFunction(model, f, sfreq);
    const out = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      let den = 0;
      for (let m = 0; m < n; m++) den += H.re[i * n + m] ** 2 + H.im[i * n + m] ** 2;
      den = Math.sqrt(den) || 1;
      for (let j = 0; j < n; j++) out[i * n + j] = Math.hypot(H.re[i * n + j], H.im[i * n + j]) / den;
    }
    return out;
  });
}

/**
 * Bivariate spectral Granger causality (Geweke 1982; Ding, Chen & Bressler 2006) from a 2-channel
 * model: f_{y→x}(f) = ln( S_xx / (S_xx − (Σ_yy − Σ_xy²/Σ_xx) |H_xy|²) ), channel 0 = x, 1 = y.
 * Its average over frequencies from 0 to Nyquist approximates the time-domain value.
 */
export function spectralGranger(model: VarModel, freqs: ArrayLike<number>, sfreq: number): { yToX: Float64Array; xToY: Float64Array } {
  if (model.n !== 2) throw new Error('spectralGranger: needs a bivariate model');
  const s = model.sigma;
  const sxx = s[0];
  const syy = s[3];
  const sxy = s[1];
  const yToX = new Float64Array(freqs.length);
  const xToY = new Float64Array(freqs.length);
  for (let k = 0; k < freqs.length; k++) {
    const H = transferFunction(model, freqs[k], sfreq);
    const S = spectralMatrix(model, freqs[k], sfreq);
    const hxy2 = H.re[1] ** 2 + H.im[1] ** 2;
    const hyx2 = H.re[2] ** 2 + H.im[2] ** 2;
    yToX[k] = Math.log(S.re[0] / (S.re[0] - (syy - (sxy * sxy) / sxx) * hxy2));
    xToY[k] = Math.log(S.re[3] / (S.re[3] - (sxx - (sxy * sxy) / syy) * hyx2));
  }
  return { yToX, xToY };
}

/**
 * Spectral radius of the VAR's companion matrix, estimated from the growth of repeated
 * applications (geometric mean over many steps, which also works for complex eigenvalues).
 * The process is stable if it is below 1.
 */
export function spectralRadius(A: ArrayLike<number>[], n: number, steps = 600): number {
  const p = A.length;
  if (p === 0) return 0;
  const dim = n * p;
  let v = new Float64Array(dim).map((_, i) => Math.sin(i + 1) + 1.1);
  let logSum = 0;
  const burn = steps / 3;
  for (let it = 0; it < steps; it++) {
    const w = new Float64Array(dim);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let k = 0; k < p; k++) for (let j = 0; j < n; j++) s += A[k][i * n + j] * v[k * n + j];
      w[i] = s;
    }
    for (let a = n; a < dim; a++) w[a] = v[a - n];
    let nn = 0;
    for (let a = 0; a < dim; a++) nn += w[a] * w[a];
    nn = Math.sqrt(nn);
    if (nn === 0) return 0;
    if (it >= burn) logSum += Math.log(nn);
    v = w.map((x) => x / nn);
  }
  return Math.exp(logSum / (steps - burn));
}
