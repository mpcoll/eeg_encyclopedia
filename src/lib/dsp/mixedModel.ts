/**
 * Small regression tools for single-trial EEG models:
 * - ordinary least squares (one participant's single trials),
 * - the summary-statistics ('two-level') group step: mean or 20% trimmed mean of per-participant
 *   coefficients, with t-based confidence intervals (Tukey–McLaughlin for the trimmed mean),
 * - a linear mixed-effects model with correlated random intercepts and slopes per participant,
 *   fitted by restricted maximum likelihood (REML) or maximum likelihood, as statsmodels' MixedLM
 *   (checked against it in src/lib/dsp/__tests__/singleTrial.test.ts).
 *
 * Matrices are row-major Float64Arrays. Sizes are small (a handful of predictors and random
 * effects), so plain dense routines are enough.
 */
import { tCrit } from './stats';

/* ---------- small dense helpers ---------- */

function cholLower(A: ArrayLike<number>, n: number): Float64Array | null {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      if (i === j) {
        if (!(s > 0)) return null;
        L[i * n + i] = Math.sqrt(s);
      } else L[i * n + j] = s / L[j * n + j];
    }
  return L;
}

/** Solve A x = b for symmetric positive-definite A (b with nRhs columns, row-major n × nRhs). */
function cholSolve(L: Float64Array, n: number, b: ArrayLike<number>, nRhs: number): Float64Array {
  const x = Float64Array.from(b);
  for (let c = 0; c < nRhs; c++) {
    for (let i = 0; i < n; i++) {
      let s = x[i * nRhs + c];
      for (let k = 0; k < i; k++) s -= L[i * n + k] * x[k * nRhs + c];
      x[i * nRhs + c] = s / L[i * n + i];
    }
    for (let i = n - 1; i >= 0; i--) {
      let s = x[i * nRhs + c];
      for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k * nRhs + c];
      x[i * nRhs + c] = s / L[i * n + i];
    }
  }
  return x;
}

function invSPD(A: ArrayLike<number>, n: number): Float64Array {
  const L = cholLower(A, n);
  if (!L) throw new Error('matrix is not positive definite');
  const I = new Float64Array(n * n);
  for (let i = 0; i < n; i++) I[i * n + i] = 1;
  return cholSolve(L, n, I, n);
}

function logdetFromChol(L: Float64Array, n: number): number {
  let s = 0;
  for (let i = 0; i < n; i++) s += 2 * Math.log(L[i * n + i]);
  return s;
}

/* ---------- OLS ---------- */

export interface OlsFit {
  beta: Float64Array;
  se: Float64Array;
  sigma2: number;
  df: number;
}

/** OLS of y on the columns of X (n × p, row-major). */
export function ols(X: ArrayLike<number>, y: ArrayLike<number>, p: number): OlsFit {
  const n = y.length;
  const XtX = new Float64Array(p * p);
  const Xty = new Float64Array(p);
  for (let t = 0; t < n; t++) {
    const o = t * p;
    for (let a = 0; a < p; a++) {
      const xa = X[o + a];
      Xty[a] += xa * y[t];
      for (let b = a; b < p; b++) XtX[a * p + b] += xa * X[o + b];
    }
  }
  for (let a = 0; a < p; a++) for (let b = 0; b < a; b++) XtX[a * p + b] = XtX[b * p + a];
  const inv = invSPD(XtX, p);
  const beta = new Float64Array(p);
  for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) beta[a] += inv[a * p + b] * Xty[b];
  let rss = 0;
  for (let t = 0; t < n; t++) {
    let f = 0;
    for (let a = 0; a < p; a++) f += X[t * p + a] * beta[a];
    rss += (y[t] - f) ** 2;
  }
  const df = n - p;
  const sigma2 = rss / df;
  return { beta, se: Float64Array.from({ length: p }, (_, a) => Math.sqrt(sigma2 * inv[a * p + a])), sigma2, df };
}

/**
 * OLS of many outcomes (e.g. every time point) on the same design: returns beta[outcome][p].
 * Y is an array of trials, each an array over outcomes.
 */
export function olsMany(X: ArrayLike<number>, Y: ArrayLike<number>[], p: number): Float64Array[] {
  const n = Y.length;
  const m = Y[0].length;
  const XtX = new Float64Array(p * p);
  for (let t = 0; t < n; t++) for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) XtX[a * p + b] += X[t * p + a] * X[t * p + b];
  const inv = invSPD(XtX, p);
  const XtY = new Float64Array(p * m);
  for (let t = 0; t < n; t++) {
    const yt = Y[t];
    for (let a = 0; a < p; a++) {
      const xa = X[t * p + a];
      for (let j = 0; j < m; j++) XtY[a * m + j] += xa * yt[j];
    }
  }
  const out: Float64Array[] = [];
  for (let j = 0; j < m; j++) {
    const b = new Float64Array(p);
    for (let a = 0; a < p; a++) {
      let s = 0;
      for (let c = 0; c < p; c++) s += inv[a * p + c] * XtY[c * m + j];
      b[a] = s;
    }
    out.push(b);
  }
  return out;
}

/* ---------- group summaries ---------- */

export interface GroupSummary {
  estimate: number;
  se: number;
  t: number;
  df: number;
  ci: [number, number];
}

/** Mean of per-participant estimates with a one-sample t interval. */
export function groupMean(x: ArrayLike<number>): GroupSummary {
  const n = x.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += x[i];
  m /= n;
  let v = 0;
  for (let i = 0; i < n; i++) v += (x[i] - m) ** 2;
  v /= n - 1;
  const se = Math.sqrt(v / n);
  const tc = tCrit(n - 1);
  return { estimate: m, se, t: m / se, df: n - 1, ci: [m - tc * se, m + tc * se] };
}

/** 20% (or gamma) trimmed mean with the Tukey–McLaughlin standard error (winsorized variance), df = n − 2g − 1. */
export function groupTrimmed(x: ArrayLike<number>, gamma = 0.2): GroupSummary {
  const n = x.length;
  const s = Array.from(x).sort((a, b) => a - b);
  const g = Math.floor(gamma * n);
  let tm = 0;
  for (let i = g; i < n - g; i++) tm += s[i];
  tm /= n - 2 * g;
  const w = s.map((v, i) => (i < g ? s[g] : i >= n - g ? s[n - g - 1] : v));
  const wm = w.reduce((a, b) => a + b, 0) / n;
  const wv = w.reduce((a, b) => a + (b - wm) ** 2, 0) / (n - 1);
  const se = Math.sqrt(wv) / ((1 - 2 * gamma) * Math.sqrt(n));
  const df = n - 2 * g - 1;
  const tc = tCrit(df);
  return { estimate: tm, se, t: tm / se, df, ci: [tm - tc * se, tm + tc * se] };
}

/* ---------- linear mixed model ---------- */

export interface LmmGroup {
  /** n_i × p fixed-effects design (row-major). */
  X: ArrayLike<number>;
  /** n_i × q random-effects design (row-major). */
  Z: ArrayLike<number>;
  y: ArrayLike<number>;
}

export interface LmmFit {
  beta: Float64Array;
  /** Standard errors of the fixed effects: sqrt(diag(σ² (Σ XᵀṼ⁻¹X)⁻¹)). */
  se: Float64Array;
  /** Residual variance σ². */
  sigma2: number;
  /** Random-effects covariance (q × q). */
  D: Float64Array;
  /** Best linear unbiased predictions of each group's random effects (q each). */
  blup: Float64Array[];
  /** Profiled (restricted) log-likelihood up to the constant used by the optimizer. */
  objective: number;
  reml: boolean;
}

interface GroupStats {
  n: number;
  XtX: Float64Array;
  Xty: Float64Array;
  yty: number;
  ZtZ: Float64Array;
  ZtX: Float64Array;
  Zty: Float64Array;
}

function groupStats(g: LmmGroup, p: number, q: number): GroupStats {
  const n = g.y.length;
  const XtX = new Float64Array(p * p);
  const Xty = new Float64Array(p);
  const ZtZ = new Float64Array(q * q);
  const ZtX = new Float64Array(q * p);
  const Zty = new Float64Array(q);
  let yty = 0;
  for (let t = 0; t < n; t++) {
    const y = g.y[t];
    yty += y * y;
    for (let a = 0; a < p; a++) {
      const xa = g.X[t * p + a];
      Xty[a] += xa * y;
      for (let b = 0; b < p; b++) XtX[a * p + b] += xa * g.X[t * p + b];
    }
    for (let a = 0; a < q; a++) {
      const za = g.Z[t * q + a];
      Zty[a] += za * y;
      for (let b = 0; b < q; b++) ZtZ[a * q + b] += za * g.Z[t * q + b];
      for (let b = 0; b < p; b++) ZtX[a * p + b] += za * g.X[t * p + b];
    }
  }
  return { n, XtX, Xty, yty, ZtZ, ZtX, Zty };
}

/** Lower-triangular factor from the unconstrained parameter vector (row by row). */
function paramsToL(theta: ArrayLike<number>, q: number): Float64Array {
  const L = new Float64Array(q * q);
  let k = 0;
  for (let i = 0; i < q; i++) for (let j = 0; j <= i; j++) L[i * q + j] = theta[k++];
  return L;
}

interface Profile {
  objective: number;
  beta: Float64Array;
  sigma2: number;
  Ainv: Float64Array;
}

function profile(stats: GroupStats[], p: number, q: number, theta: ArrayLike<number>, reml: boolean, keep = false): Profile | null {
  const L = paramsToL(theta, q);
  const A = new Float64Array(p * p);
  const b = new Float64Array(p);
  let c = 0;
  let logdetV = 0;
  let N = 0;
  for (const s of stats) {
    N += s.n;
    // LtZtZL, LtZtX, LtZty
    const LtZtZ = new Float64Array(q * q);
    for (let i = 0; i < q; i++) for (let j = 0; j < q; j++) {
      let acc = 0;
      for (let k = 0; k < q; k++) acc += L[k * q + i] * s.ZtZ[k * q + j];
      LtZtZ[i * q + j] = acc;
    }
    const M = new Float64Array(q * q);
    for (let i = 0; i < q; i++) for (let j = 0; j < q; j++) {
      let acc = i === j ? 1 : 0;
      for (let k = 0; k < q; k++) acc += LtZtZ[i * q + k] * L[k * q + j];
      M[i * q + j] = acc;
    }
    const Mc = cholLower(M, q);
    if (!Mc) return null;
    logdetV += logdetFromChol(Mc, q);
    const LtZtX = new Float64Array(q * p);
    const LtZty = new Float64Array(q);
    for (let i = 0; i < q; i++) {
      for (let a = 0; a < p; a++) {
        let acc = 0;
        for (let k = 0; k < q; k++) acc += L[k * q + i] * s.ZtX[k * p + a];
        LtZtX[i * p + a] = acc;
      }
      let acc = 0;
      for (let k = 0; k < q; k++) acc += L[k * q + i] * s.Zty[k];
      LtZty[i] = acc;
    }
    const MiX = cholSolve(Mc, q, LtZtX, p);
    const Miy = cholSolve(Mc, q, LtZty, 1);
    for (let a = 0; a < p; a++) {
      for (let d = 0; d < p; d++) {
        let acc = 0;
        for (let k = 0; k < q; k++) acc += LtZtX[k * p + a] * MiX[k * p + d];
        A[a * p + d] += s.XtX[a * p + d] - acc;
      }
      let acc = 0;
      for (let k = 0; k < q; k++) acc += LtZtX[k * p + a] * Miy[k];
      b[a] += s.Xty[a] - acc;
    }
    let acc = 0;
    for (let k = 0; k < q; k++) acc += LtZty[k] * Miy[k];
    c += s.yty - acc;
  }
  const Ac = cholLower(A, p);
  if (!Ac) return null;
  const beta = cholSolve(Ac, p, b, 1);
  let bb = 0;
  for (let a = 0; a < p; a++) bb += b[a] * beta[a];
  const r = c - bb;
  const dof = reml ? N - p : N;
  const sigma2 = r / dof;
  if (!(sigma2 > 0)) return null;
  let objective = -0.5 * (dof * (1 + Math.log(2 * Math.PI * sigma2)) + logdetV);
  if (reml) objective -= 0.5 * logdetFromChol(Ac, p);
  return { objective, beta, sigma2, Ainv: keep ? invSPD(A, p) : new Float64Array(0) };
}

/** Nelder-Mead minimization (small problems). */
export function nelderMead(f: (x: number[]) => number, x0: number[], opts: { step?: number; maxIter?: number; tol?: number } = {}): { x: number[]; f: number } {
  const n = x0.length;
  const step = opts.step ?? 0.5;
  const maxIter = opts.maxIter ?? 2000;
  const tol = opts.tol ?? 1e-12;
  let pts: number[][] = [x0.slice()];
  for (let i = 0; i < n; i++) {
    const p = x0.slice();
    p[i] += p[i] !== 0 ? step * Math.abs(p[i]) + step * 0.1 : step;
    pts.push(p);
  }
  let vals = pts.map(f);
  for (let it = 0; it < maxIter; it++) {
    const order = vals.map((v, i) => i).sort((a, b) => vals[a] - vals[b]);
    pts = order.map((i) => pts[i]);
    vals = order.map((i) => vals[i]);
    if (Math.abs(vals[n] - vals[0]) <= tol * (Math.abs(vals[0]) + 1e-30)) {
      let spread = 0;
      for (let i = 1; i <= n; i++) for (let j = 0; j < n; j++) spread = Math.max(spread, Math.abs(pts[i][j] - pts[0][j]));
      if (spread < 1e-9) break;
    }
    const cen = new Array(n).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) cen[j] += pts[i][j] / n;
    const at = (t: number) => cen.map((c, j) => c + t * (pts[n][j] - c));
    const xr = at(-1);
    const fr = f(xr);
    if (fr < vals[0]) {
      const xe = at(-2);
      const fe = f(xe);
      if (fe < fr) {
        pts[n] = xe;
        vals[n] = fe;
      } else {
        pts[n] = xr;
        vals[n] = fr;
      }
    } else if (fr < vals[n - 1]) {
      pts[n] = xr;
      vals[n] = fr;
    } else {
      const outside = fr < vals[n];
      const xc = at(outside ? -0.5 : 0.5);
      const fc = f(xc);
      if (fc < (outside ? fr : vals[n])) {
        pts[n] = xc;
        vals[n] = fc;
      } else {
        for (let i = 1; i <= n; i++) {
          pts[i] = pts[i].map((v, j) => pts[0][j] + 0.5 * (v - pts[0][j]));
          vals[i] = f(pts[i]);
        }
      }
    }
  }
  let best = 0;
  for (let i = 1; i <= n; i++) if (vals[i] < vals[best]) best = i;
  return { x: pts[best], f: vals[best] };
}

/**
 * Linear mixed model y = Xβ + Zb + ε, b ~ N(0, D) independently per group, ε ~ N(0, σ²I),
 * by REML (default) or ML. D is unstructured (correlated random effects).
 */
export function fitLmm(groups: LmmGroup[], p: number, q: number, opts: { reml?: boolean; restarts?: number } = {}): LmmFit {
  const reml = opts.reml ?? true;
  const stats = groups.map((g) => groupStats(g, p, q));
  const nTheta = (q * (q + 1)) / 2;
  const f = (th: number[]) => {
    const pr = profile(stats, p, q, th, reml);
    return pr ? -pr.objective : 1e300;
  };
  // starting points: identity-like factors at a few scales
  const starts: number[][] = [];
  for (const sc of [1, 0.3, 3, 0.1]) {
    const th: number[] = [];
    for (let i = 0; i < q; i++) for (let j = 0; j <= i; j++) th.push(i === j ? sc : 0);
    starts.push(th);
  }
  let best: { x: number[]; f: number } | null = null;
  for (const s of starts.slice(0, Math.max(1, opts.restarts ?? 4))) {
    let r = nelderMead(f, s, { step: 0.5, maxIter: 4000 });
    r = nelderMead(f, r.x, { step: 0.05, maxIter: 4000 }); // restart to polish
    if (!best || r.f < best.f) best = r;
  }
  const theta = (best as { x: number[] }).x;
  const pr = profile(stats, p, q, theta, reml, true) as Profile;
  const L = paramsToL(theta, q);
  const D = new Float64Array(q * q);
  for (let i = 0; i < q; i++) for (let j = 0; j < q; j++) {
    let acc = 0;
    for (let k = 0; k < q; k++) acc += L[i * q + k] * L[j * q + k];
    D[i * q + j] = acc * pr.sigma2;
  }
  // BLUPs: b_i = L M⁻¹ Lᵀ Zᵀ(y − Xβ)
  const blup = stats.map((s) => {
    const Ztr = new Float64Array(q);
    for (let i = 0; i < q; i++) {
      let acc = s.Zty[i];
      for (let a = 0; a < p; a++) acc -= s.ZtX[i * p + a] * pr.beta[a];
      Ztr[i] = acc;
    }
    const M = new Float64Array(q * q);
    for (let i = 0; i < q; i++) for (let j = 0; j < q; j++) {
      let acc = i === j ? 1 : 0;
      for (let k = 0; k < q; k++) for (let m = 0; m < q; m++) acc += L[k * q + i] * s.ZtZ[k * q + m] * L[m * q + j];
      M[i * q + j] = acc;
    }
    const LtZtr = new Float64Array(q);
    for (let i = 0; i < q; i++) for (let k = 0; k < q; k++) LtZtr[i] += L[k * q + i] * Ztr[k];
    const Mc = cholLower(M, q) as Float64Array;
    const u = cholSolve(Mc, q, LtZtr, 1);
    const bi = new Float64Array(q);
    for (let i = 0; i < q; i++) for (let k = 0; k < q; k++) bi[i] += L[i * q + k] * u[k];
    return bi;
  });
  const se = Float64Array.from({ length: p }, (_, a) => Math.sqrt(pr.sigma2 * pr.Ainv[a * p + a]));
  return { beta: pr.beta, se, sigma2: pr.sigma2, D, blup, objective: pr.objective, reml };
}
