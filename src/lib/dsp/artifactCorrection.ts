/**
 * Artifact handling without ICA for the browser demos: trial-rejection criteria, EOG regression
 * (as in MNE's EOGRegression), a simplified artifact subspace reconstruction (ASR) and a small
 * FastICA used by the comparison page. Checked against Python reference values in
 * __tests__/artifactCorrection.test.ts (fixtures from data/scripts/make_artifact_correction_fixtures.py).
 *
 * Data are channel-major: X[channel][sample].
 */

export type Rows = Float64Array[];

/* ---------------- Rejection criteria ---------------- */

/** Peak-to-peak amplitude of x[i0:i1]. */
export function peakToPeak(x: ArrayLike<number>, i0 = 0, i1 = x.length): number {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = i0; i < i1; i++) {
    const v = x[i];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return hi - lo;
}

/** Largest absolute value of x[i0:i1]. */
export function maxAbs(x: ArrayLike<number>, i0 = 0, i1 = x.length): number {
  let m = 0;
  for (let i = i0; i < i1; i++) m = Math.max(m, Math.abs(x[i]));
  return m;
}

/**
 * Step function (as in ERPLAB's pop_artstep): slide a window of `win` samples in steps of `step`
 * samples and return the largest absolute difference between the mean of its second half and the
 * mean of its first half. Large for step-like deflections (saccades), small for slow drifts and
 * for high-frequency noise.
 */
export function stepMax(x: ArrayLike<number>, win: number, step: number): number {
  const half = Math.floor(win / 2);
  let best = 0;
  for (let s = 0; s + 2 * half <= x.length; s += step) {
    let a = 0;
    let b = 0;
    for (let i = 0; i < half; i++) {
      a += x[s + i];
      b += x[s + half + i];
    }
    best = Math.max(best, Math.abs(b - a) / half);
  }
  return best;
}

/* ---------------- Small dense linear algebra ---------------- */

export type Mat = number[][];

export function zeros(r: number, c: number): Mat {
  return Array.from({ length: r }, () => new Array<number>(c).fill(0));
}

export function eye(n: number): Mat {
  const m = zeros(n, n);
  for (let i = 0; i < n; i++) m[i][i] = 1;
  return m;
}

export function matmul(A: Mat, B: Mat): Mat {
  const r = A.length;
  const k = B.length;
  const c = B[0].length;
  const out = zeros(r, c);
  for (let i = 0; i < r; i++)
    for (let p = 0; p < k; p++) {
      const a = A[i][p];
      if (a === 0) continue;
      const Bp = B[p];
      const oi = out[i];
      for (let j = 0; j < c; j++) oi[j] += a * Bp[j];
    }
  return out;
}

export function transpose(A: Mat): Mat {
  return A[0].map((_, j) => A.map((row) => row[j]));
}

/** Apply a matrix to channel-major data: Y = A X. */
export function applyMatrix(A: Mat, X: Rows): Rows {
  const n = X[0].length;
  return A.map((row) => {
    const y = new Float64Array(n);
    row.forEach((a, j) => {
      if (a === 0) return;
      const xj = X[j];
      for (let t = 0; t < n; t++) y[t] += a * xj[t];
    });
    return y;
  });
}

/**
 * Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations. Returns eigenvalues in
 * ascending order and the matching eigenvectors as the columns of `vectors`.
 */
export function symEig(S: Mat): { values: number[]; vectors: Mat } {
  const n = S.length;
  const A = S.map((r) => r.slice());
  const V = eye(n);
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
    if (off < 1e-30 * Math.max(1e-300, A.reduce((s, r, i) => s + r[i] * r[i], 0))) break;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        const apq = A[p][q];
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k][p];
          const akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k];
          const aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p];
          const vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => A[a][a] - A[b][b]);
  return { values: order.map((i) => A[i][i]), vectors: V.map((row) => order.map((i) => row[i])) };
}

/** Square root of a symmetric positive semi-definite matrix. */
export function sqrtmSym(S: Mat): Mat {
  const { values, vectors } = symEig(S);
  const n = S.length;
  const out = zeros(n, n);
  for (let k = 0; k < n; k++) {
    const s = Math.sqrt(Math.max(values[k], 0));
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out[i][j] += vectors[i][k] * s * vectors[j][k];
  }
  return out;
}

/** Moore-Penrose pseudo-inverse via the eigen-decomposition of AᵀA (fine for the small matrices used here). */
export function pinv(A: Mat, rtol = 1e-10): Mat {
  const At = transpose(A);
  const { values, vectors } = symEig(matmul(At, A));
  const n = values.length;
  const tol = rtol * Math.max(...values.map(Math.abs), 1e-300);
  const inv = zeros(n, n);
  for (let k = 0; k < n; k++) {
    if (values[k] <= tol) continue;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) inv[i][j] += (vectors[i][k] * vectors[j][k]) / values[k];
  }
  return matmul(inv, At);
}

/** Solve the symmetric positive-definite system S x = b (Cholesky). */
export function solveSPD(S: Mat, b: number[]): number[] {
  const n = S.length;
  const L = zeros(n, n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = S[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-300)) : s / L[j][j];
    }
  const y = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= L[i][k] * y[k];
    y[i] = s / L[i][i];
  }
  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i];
    for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k];
    x[i] = s / L[i][i];
  }
  return x;
}

/** Covariance (not normalized by the mean: data are assumed zero-mean) of X[:, i0:i1]. */
export function covariance(X: Rows, i0 = 0, i1 = X[0].length): Mat {
  const c = X.length;
  const C = zeros(c, c);
  const n = Math.max(1, i1 - i0);
  for (let i = 0; i < c; i++)
    for (let j = i; j < c; j++) {
      const xi = X[i];
      const xj = X[j];
      let s = 0;
      for (let t = i0; t < i1; t++) s += xi[t] * xj[t];
      C[i][j] = C[j][i] = s / n;
    }
  return C;
}

/* ---------------- EOG regression (as MNE's EOGRegression) ---------------- */

/**
 * Regression coefficients of each EEG channel on the EOG channels. `segments` is a list of
 * [eeg rows, eog rows] pairs (one per epoch, or a single pair for continuous data); as in MNE,
 * every channel is demeaned within each segment before the least-squares fit.
 */
export function eogRegressionFit(segments: { eeg: Rows; eog: Rows }[]): Mat {
  const nEeg = segments[0].eeg.length;
  const nEog = segments[0].eog.length;
  const covRef = zeros(nEog, nEog);
  const cross = zeros(nEeg, nEog);
  for (const { eeg, eog } of segments) {
    const ref = eog.map(demean);
    const dat = eeg.map(demean);
    const n = ref[0].length;
    for (let a = 0; a < nEog; a++)
      for (let b = a; b < nEog; b++) {
        let s = 0;
        for (let t = 0; t < n; t++) s += ref[a][t] * ref[b][t];
        covRef[a][b] += s;
        if (b !== a) covRef[b][a] += s;
      }
    for (let i = 0; i < nEeg; i++)
      for (let a = 0; a < nEog; a++) {
        let s = 0;
        for (let t = 0; t < n; t++) s += dat[i][t] * ref[a][t];
        cross[i][a] += s;
      }
  }
  return cross.map((row) => solveSPD(covRef, row));
}

/** Subtract coef × (demeaned EOG) from each EEG channel, as MNE's EOGRegression.apply. */
export function eogRegressionApply(coef: Mat, eeg: Rows, eog: Rows): Rows {
  const ref = eog.map(demean);
  return eeg.map((x, i) => {
    const y = Float64Array.from(x);
    coef[i].forEach((b, a) => {
      for (let t = 0; t < y.length; t++) y[t] -= b * ref[a][t];
    });
    return y;
  });
}

export function demean(x: ArrayLike<number>): Float64Array {
  let m = 0;
  for (let i = 0; i < x.length; i++) m += x[i];
  m /= x.length || 1;
  return Float64Array.from(x as ArrayLike<number>, (v) => v - m);
}

/* ---------------- Simplified artifact subspace reconstruction ---------------- */

/**
 * Spectral shaping used for ASR statistics, after clean_asr: gain 3 below 2 Hz and above 40 Hz,
 * 0.33 between 3 and 13 Hz (where EEG has most power), 1 between 16 and 40 Hz, linear in between.
 * Implemented as a 65-tap linear-phase FIR (frequency sampling, Hann window), applied without delay.
 */
export function asrShapingTaps(sfreq: number, nTaps = 65): number[] {
  const nyq = sfreq / 2;
  const f = [0, 2, 3, 13, 16, 40, Math.min(80, nyq - 1), nyq];
  const a = [3, 0.75, 0.33, 0.33, 1, 1, 3, 3];
  const gain = (fr: number) => {
    for (let i = 1; i < f.length; i++) if (fr <= f[i]) return a[i - 1] + ((a[i] - a[i - 1]) * (fr - f[i - 1])) / (f[i] - f[i - 1] || 1);
    return a[a.length - 1];
  };
  const L = 512;
  const half = (nTaps - 1) / 2;
  const taps: number[] = [];
  for (let k = 0; k < nTaps; k++) {
    const m = k - half;
    // inverse DFT of the real, even amplitude response
    let h = gain(0);
    for (let j = 1; j < L / 2; j++) h += 2 * gain((j * sfreq) / L) * Math.cos((2 * Math.PI * j * m) / L);
    h += gain(nyq) * Math.cos(Math.PI * m);
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * (k + 1)) / (nTaps + 1));
    taps.push((h / L) * w);
  }
  return taps;
}

/** Apply the ASR shaping filter to each channel ('same'-length convolution, zero padding). */
export function asrShape(X: Rows, sfreq: number): Rows {
  const taps = asrShapingTaps(sfreq);
  const half = (taps.length - 1) / 2;
  return X.map((x) => {
    const n = x.length;
    const y = new Float64Array(n);
    for (let t = 0; t < n; t++) {
      let s = 0;
      const k0 = Math.max(0, t + half - (n - 1));
      const k1 = Math.min(taps.length - 1, t + half);
      for (let k = k0; k <= k1; k++) s += taps[k] * x[t + half - k];
      y[t] = s;
    }
    return y;
  });
}

export interface AsrState {
  /** Mixing matrix: square root of the calibration covariance. */
  M: Mat;
  /** Threshold operator: diag(mu + cutoff·sigma) Vᵀ, in the calibration component space. */
  T: Mat;
}

/**
 * Calibrate ASR on clean data. As in the reference implementation (Kothe's clean_asr, asrpy), the
 * statistics are computed on spectrally shaped data (asrShape). Simplified: plain covariance
 * instead of the geometric median of block covariances, a linear-phase FIR instead of the
 * Yule-Walker IIR shaping filter, and a quantile fit of the lower half of the component RMS distribution
 * instead of the truncated generalized-Gaussian fit.
 */
export function asrCalibrate(X0: Rows, sfreq: number, cutoff: number, winSec = 0.5, overlap = 0.66, shape = true): AsrState {
  const X = shape ? asrShape(X0, sfreq) : X0;
  const C = X.length;
  const n = X[0].length;
  const cov = covariance(X);
  const M = sqrtmSym(cov);
  const { vectors: V } = symEig(M);
  const N = Math.round(winSec * sfreq);
  const step = Math.max(1, Math.round(N * (1 - overlap)));
  const thr: number[] = [];
  for (let c = 0; c < C; c++) {
    // component activation: |Vᵀ X| for component c
    const act = new Float64Array(n);
    for (let j = 0; j < C; j++) {
      const v = V[j][c];
      const xj = X[j];
      for (let t = 0; t < n; t++) act[t] += v * xj[t];
    }
    const rms: number[] = [];
    for (let s = 0; s + N <= n; s += step) {
      let ss = 0;
      for (let t = s; t < s + N; t++) ss += act[t] * act[t];
      rms.push(Math.sqrt(ss / N));
    }
    // Like the reference truncated fit, use only the lower (clean) part of the distribution:
    // mu = median, sigma from the 15th-50th percentile spread of a Gaussian.
    const sorted = rms.slice().sort((a, b) => a - b);
    const q = (p: number) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(p * (sorted.length - 1))))];
    const mu = q(0.5);
    const sigma = (mu - q(0.15)) / 1.0364;
    thr.push(mu + cutoff * sigma);
  }
  const T = transpose(V).map((row, c) => row.map((v) => v * thr[c]));
  return { M, T };
}

export interface AsrResult {
  Y: Rows;
  /** Fraction of update points at which at least one component was removed. */
  fractionModified: number;
  /** Number of components removed at each update point, and the update points (sample indices). */
  removed: number[];
  updates: number[];
}

/**
 * Process data with a calibrated ASR state. At update points every `stepSec`, the covariance of the
 * window of `winSec` centred on the point (of the shaped data) is decomposed; components whose variance exceeds the
 * calibrated threshold (at most `maxDims` of the channels) are dropped and reconstructed from the
 * rest, R = M pinv(keep ∘ VᵀM) Vᵀ, which is applied to the unshaped data. Between update points, successive reconstruction matrices are
 * blended with a raised cosine, as in the reference implementation.
 */
export function asrProcess(X: Rows, sfreq: number, state: AsrState, winSec = 0.5, stepSec = 0.25, maxDims = 0.66, shape = true): AsrResult {
  const Xs = shape ? asrShape(X, sfreq) : X;
  const C = X.length;
  const n = X[0].length;
  const N = Math.round(winSec * sfreq);
  const step = Math.max(1, Math.round(stepSec * sfreq));
  const maxRemove = Math.floor(maxDims * C);
  const updates: number[] = [];
  const Rs: Mat[] = [];
  const removed: number[] = [];
  for (let u = 0; u < n; u += step) updates.push(u);
  if (updates[updates.length - 1] !== n - 1) updates.push(n - 1);
  for (const u of updates) {
    const i0 = Math.max(0, Math.min(n - N, u - (N >> 1)));
    const cov = covariance(Xs, i0, Math.min(n, i0 + N));
    const { values: D, vectors: V } = symEig(cov);
    const TV = matmul(state.T, V);
    const keep = D.map((d, k) => {
      let s = 0;
      for (let r = 0; r < C; r++) s += TV[r][k] * TV[r][k];
      return d < s || k < C - maxRemove;
    });
    const nRemoved = keep.filter((k) => !k).length;
    removed.push(nRemoved);
    if (nRemoved === 0) {
      Rs.push(eye(C));
    } else {
      const VtM = matmul(transpose(V), state.M).map((row, k) => (keep[k] ? row : row.map(() => 0)));
      Rs.push(matmul(matmul(state.M, pinv(VtM)), transpose(V)));
    }
  }
  const Y = X.map(() => new Float64Array(n));
  // first update point: apply its R
  for (let c = 0; c < C; c++) {
    let s = 0;
    for (let j = 0; j < C; j++) s += Rs[0][c][j] * X[j][0];
    Y[c][0] = s;
  }
  for (let k = 1; k < updates.length; k++) {
    const a = updates[k - 1];
    const b = updates[k];
    const len = b - a;
    const R0 = Rs[k - 1];
    const R1 = Rs[k];
    for (let t = a + 1; t <= b; t++) {
      const w = (1 - Math.cos((Math.PI * (t - a)) / len)) / 2;
      for (let c = 0; c < C; c++) {
        let s0 = 0;
        let s1 = 0;
        for (let j = 0; j < C; j++) {
          const x = X[j][t];
          s0 += R0[c][j] * x;
          s1 += R1[c][j] * x;
        }
        Y[c][t] = w * s1 + (1 - w) * s0;
      }
    }
  }
  return { Y, fractionModified: removed.filter((r) => r > 0).length / removed.length, removed, updates };
}

/* ---------------- FastICA (symmetric, logcosh) ---------------- */

export interface IcaFit {
  /** Unmixing matrix (components × channels): S = W (X − mean). */
  unmixing: Mat;
  /** Mixing matrix (channels × components): the columns are the component topographies. */
  mixing: Mat;
  mean: number[];
  iterations: number;
}

/**
 * FastICA with symmetric decorrelation and the logcosh contrast (scikit-learn's defaults), on
 * PCA-whitened data. `rand` provides the initial rotation. Small and dependency-free; enough for
 * the 19-channel simulations of the comparison page.
 */
export function fastica(X: Rows, rand: () => number, maxIter = 200, tol = 1e-4): IcaFit {
  const C = X.length;
  const n = X[0].length;
  const mean = X.map((x) => x.reduce((s, v) => s + v, 0) / n);
  const Xc = X.map((x, i) => Float64Array.from(x, (v) => v - mean[i]));
  const { values, vectors } = symEig(covariance(Xc));
  // whitening K = D^-1/2 Eᵀ
  const K = transpose(vectors).map((row, k) => row.map((v) => v / Math.sqrt(Math.max(values[k], 1e-300))));
  const Z = applyMatrix(K, Xc);
  let W = symDecorrelate(Array.from({ length: C }, () => Array.from({ length: C }, () => rand() * 2 - 1)));
  let it = 0;
  for (; it < maxIter; it++) {
    const WZ = applyMatrix(W, Z);
    const Wn = zeros(C, C);
    for (let i = 0; i < C; i++) {
      const y = WZ[i];
      let gp = 0;
      const row = Wn[i];
      for (let t = 0; t < n; t++) {
        const g = Math.tanh(y[t]);
        gp += 1 - g * g;
        for (let j = 0; j < C; j++) row[j] += g * Z[j][t];
      }
      for (let j = 0; j < C; j++) row[j] = row[j] / n - (gp / n) * W[i][j];
    }
    const W1 = symDecorrelate(Wn);
    let lim = 0;
    for (let i = 0; i < C; i++) {
      let d = 0;
      for (let j = 0; j < C; j++) d += W1[i][j] * W[i][j];
      lim = Math.max(lim, Math.abs(Math.abs(d) - 1));
    }
    W = W1;
    if (lim < tol) break;
  }
  const unmixing = matmul(W, K);
  return { unmixing, mixing: pinv(unmixing), mean, iterations: it + 1 };
}

function symDecorrelate(W: Mat): Mat {
  // W ← (W Wᵀ)^-1/2 W
  const { values, vectors } = symEig(matmul(W, transpose(W)));
  const n = W.length;
  const S = zeros(n, n);
  for (let k = 0; k < n; k++) {
    const s = 1 / Math.sqrt(Math.max(values[k], 1e-300));
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) S[i][j] += vectors[i][k] * s * vectors[j][k];
  }
  return matmul(S, W);
}

/** Component time courses S = W (X − mean). */
export function icaSources(ica: IcaFit, X: Rows): Rows {
  return applyMatrix(ica.unmixing, X.map((x, i) => Float64Array.from(x, (v) => v - ica.mean[i])));
}

/** Remove the listed components: X − A_excl S_excl. */
export function icaRemove(ica: IcaFit, X: Rows, exclude: number[]): Rows {
  if (!exclude.length) return X.map((x) => Float64Array.from(x));
  const S = icaSources(ica, X);
  return X.map((x, c) => {
    const y = Float64Array.from(x);
    for (const k of exclude) {
      const a = ica.mixing[c][k];
      const s = S[k];
      for (let t = 0; t < y.length; t++) y[t] -= a * s[t];
    }
    return y;
  });
}

/** Pearson correlation. */
export function corr(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = Math.min(a.length, b.length);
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
    const x = a[i] - ma;
    const y = b[i] - mb;
    sab += x * y;
    saa += x * x;
    sbb += y * y;
  }
  return sab / Math.sqrt(saa * sbb || 1e-300);
}
