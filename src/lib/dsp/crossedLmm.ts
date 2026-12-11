/**
 * Linear mixed model with crossed, independent variance components, fitted by REML or ML.
 *
 *   y = Xβ + Σ_k Z_k b_k + ε,   b_k ~ N(0, σ_k² I),  ε ~ N(0, σ² I)
 *
 * Each random term k has a grouping factor (one level per trial, e.g. participant or item) and a
 * covariate (1 for a random intercept, a predictor such as condition for a random slope), so a term
 * contributes one column per level to Z. Terms are independent (no correlation between a
 * participant's intercept and slope): lme4's `(1 | s) + (0 + c | s) + (1 | item)`, written
 * `(1 + c || s) + (1 | item)`, or statsmodels' MixedLM with variance components.
 *
 * The profiled deviance is the one of lme4 (Bates et al., 2015): with relative factors θ_k = σ_k / σ
 * and Λ = diag(θ), L Lᵀ = Λ ZᵀZ Λ + I, everything else follows from the cross-products
 * ZᵀZ, ZᵀX, Zᵀy, XᵀX, Xᵀy and yᵀy, which are computed once: an evaluation costs O(q³) for q random
 * effects, independently of the number of trials.
 */
import { nelderMead } from './mixedModel';

export interface RandomTerm {
  /** Display name, e.g. 'participant', 'participant × condition', 'item'. */
  name: string;
  /** Level of the grouping factor for every observation (0 … nLevels − 1). */
  group: ArrayLike<number>;
  nLevels: number;
  /** Covariate multiplying the term (omit for a random intercept). */
  covariate?: ArrayLike<number>;
}

export interface CrossedLmmData {
  y: ArrayLike<number>;
  /** n × p fixed-effects design, row-major. */
  X: ArrayLike<number>;
  p: number;
  terms: RandomTerm[];
}

export interface CrossedLmmFit {
  beta: Float64Array;
  se: Float64Array;
  /** Residual variance σ². */
  sigma2: number;
  /** Variance of each random term, σ_k². */
  variances: Float64Array;
  /** Relative standard deviations θ_k = σ_k / σ at the optimum. */
  theta: Float64Array;
  /** −2 log-likelihood (ML) or −2 restricted log-likelihood (REML), including the 2π constant. */
  deviance: number;
  /** log-likelihood = −deviance / 2. */
  logLik: number;
  reml: boolean;
  /** Number of deviance evaluations. */
  nEval: number;
}

interface CrossProducts {
  n: number;
  p: number;
  q: number;
  /** Term index of each random-effect column. */
  colTerm: Int32Array;
  /** First structurally non-zero column of each row of ZᵀZ (envelope of the Cholesky factor). */
  first: Int32Array;
  ZtZ: Float64Array; // q × q
  ZtX: Float64Array; // q × p
  Zty: Float64Array; // q
  XtX: Float64Array; // p × p
  Xty: Float64Array; // p
  yty: number;
}

/**
 * Column layout of Z: terms that share a grouping factor (e.g. a participant's intercept and slope)
 * are interleaved level by level, so that their block of ZᵀZ is banded; factors with fewer levels
 * come last, where the Cholesky factor is dense. The envelope Cholesky below then skips the zeros.
 */
function layout(terms: RandomTerm[]): { col: (k: number, level: number) => number; q: number } {
  const groups: { key: ArrayLike<number>; nLevels: number; members: number[] }[] = [];
  terms.forEach((t, k) => {
    const g = groups.find((x) => x.key === t.group && x.nLevels === t.nLevels);
    if (g) g.members.push(k);
    else groups.push({ key: t.group, nLevels: t.nLevels, members: [k] });
  });
  groups.sort((a, b) => b.nLevels * b.members.length - a.nLevels * a.members.length);
  const base = new Int32Array(terms.length);
  const width = new Int32Array(terms.length);
  const idx = new Int32Array(terms.length);
  let q = 0;
  for (const g of groups) {
    g.members.forEach((k, j) => {
      base[k] = q;
      width[k] = g.members.length;
      idx[k] = j;
    });
    q += g.nLevels * g.members.length;
  }
  return { col: (k, level) => base[k] + level * width[k] + idx[k], q };
}

export function crossProducts(d: CrossedLmmData): CrossProducts {
  const n = d.y.length;
  const p = d.p;
  const { col, q } = layout(d.terms);
  const colTerm = new Int32Array(q);
  d.terms.forEach((t, k) => {
    for (let l = 0; l < t.nLevels; l++) colTerm[col(k, l)] = k;
  });
  const ZtZ = new Float64Array(q * q);
  const ZtX = new Float64Array(q * p);
  const Zty = new Float64Array(q);
  const XtX = new Float64Array(p * p);
  const Xty = new Float64Array(p);
  const touched = new Uint8Array(q * q);
  let yty = 0;
  const cols = new Int32Array(d.terms.length);
  const vals = new Float64Array(d.terms.length);
  for (let i = 0; i < n; i++) {
    const yi = d.y[i];
    yty += yi * yi;
    for (let a = 0; a < p; a++) {
      const xa = d.X[i * p + a];
      Xty[a] += xa * yi;
      for (let b = 0; b < p; b++) XtX[a * p + b] += xa * d.X[i * p + b];
    }
    for (let k = 0; k < d.terms.length; k++) {
      const t = d.terms[k];
      cols[k] = col(k, t.group[i]);
      vals[k] = t.covariate ? t.covariate[i] : 1;
    }
    for (let k = 0; k < cols.length; k++) {
      const c = cols[k];
      const v = vals[k];
      Zty[c] += v * yi;
      for (let a = 0; a < p; a++) ZtX[c * p + a] += v * d.X[i * p + a];
      for (let l = 0; l < cols.length; l++) {
        ZtZ[c * q + cols[l]] += v * vals[l];
        touched[c * q + cols[l]] = 1;
      }
    }
  }
  const first = new Int32Array(q);
  for (let i = 0; i < q; i++) {
    let f = i;
    for (let j = 0; j < i; j++)
      if (touched[i * q + j]) {
        f = j;
        break;
      }
    first[i] = f;
  }
  return { n, p, q, colTerm, first, ZtZ, ZtX, Zty, XtX, Xty, yty };
}

/** The same cross-products for a model keeping only some fixed-effect columns (e.g. for a likelihood-ratio test). */
export function keepFixed(cp: CrossProducts, keep: number[]): CrossProducts {
  const p = keep.length;
  const ZtX = new Float64Array(cp.q * p);
  for (let c = 0; c < cp.q; c++) keep.forEach((a, j) => (ZtX[c * p + j] = cp.ZtX[c * cp.p + a]));
  const XtX = new Float64Array(p * p);
  keep.forEach((a, i) => keep.forEach((b, j) => (XtX[i * p + j] = cp.XtX[a * cp.p + b])));
  return { ...cp, p, ZtX, XtX, Xty: Float64Array.from(keep, (a) => cp.Xty[a]) };
}

/**
 * In-place lower Cholesky of a symmetric positive definite m × m matrix whose rows are zero left of
 * first[i] (envelope / skyline Cholesky: no fill-in outside the envelope). Returns log det or NaN.
 */
function cholLower(A: Float64Array, m: number, first?: Int32Array): number {
  let logdet = 0;
  for (let j = 0; j < m; j++) {
    const fj = first ? first[j] : 0;
    let s = A[j * m + j];
    for (let k = fj; k < j; k++) s -= A[j * m + k] * A[j * m + k];
    if (!(s > 0)) return NaN;
    const ljj = Math.sqrt(s);
    A[j * m + j] = ljj;
    logdet += 2 * Math.log(ljj);
    for (let i = j + 1; i < m; i++) {
      const fi = first ? first[i] : 0;
      if (fi > j) continue;
      let t = A[i * m + j];
      for (let k = Math.max(fi, fj); k < j; k++) t -= A[i * m + k] * A[j * m + k];
      A[i * m + j] = t / ljj;
    }
    for (let k = j + 1; k < m; k++) A[j * m + k] = 0;
  }
  return logdet;
}

/** Solve L x = b (L lower, m × m) in place on b. */
function forward(L: Float64Array, m: number, b: Float64Array, stride = 1, offset = 0, first?: Int32Array): void {
  for (let i = 0; i < m; i++) {
    let s = b[offset + i * stride];
    for (let k = first ? first[i] : 0; k < i; k++) s -= L[i * m + k] * b[offset + k * stride];
    b[offset + i * stride] = s / L[i * m + i];
  }
}

/** Solve Lᵀ x = b (L lower) in place on b. */
function backward(L: Float64Array, m: number, b: Float64Array): void {
  for (let i = m - 1; i >= 0; i--) {
    let s = b[i];
    for (let k = i + 1; k < m; k++) s -= L[k * m + i] * b[k];
    b[i] = s / L[i * m + i];
  }
}

interface Evaluation {
  deviance: number;
  beta: Float64Array;
  sigma2: number;
  /** (XᵀX − RZXᵀRZX)⁻¹, p × p: Var(β̂) = σ² times this. */
  covUnscaled: Float64Array;
}

/** Profiled deviance at θ (one value per term). */
export function profiledDeviance(cp: CrossProducts, theta: ArrayLike<number>, reml: boolean, full = false): Evaluation | null {
  const { n, p, q, colTerm } = cp;
  const lam = new Float64Array(q);
  for (let c = 0; c < q; c++) lam[c] = Math.abs(theta[colTerm[c]]);
  // L Lᵀ = Λ ZᵀZ Λ + I
  const L = new Float64Array(q * q);
  for (let i = 0; i < q; i++) {
    for (let j = cp.first[i]; j <= i; j++) L[i * q + j] = lam[i] * cp.ZtZ[i * q + j] * lam[j];
    L[i * q + i] += 1;
  }
  const logdetL = cholLower(L, q, cp.first);
  if (!Number.isFinite(logdetL)) return null;
  // cu = L⁻¹ Λ Zᵀy ; RZX = L⁻¹ Λ ZᵀX (q × p)
  const cu = new Float64Array(q);
  for (let c = 0; c < q; c++) cu[c] = lam[c] * cp.Zty[c];
  forward(L, q, cu, 1, 0, cp.first);
  const RZX = new Float64Array(q * p);
  for (let c = 0; c < q; c++) for (let a = 0; a < p; a++) RZX[c * p + a] = lam[c] * cp.ZtX[c * p + a];
  for (let a = 0; a < p; a++) forward(L, q, RZX, p, a, cp.first);
  // A = XᵀX − RZXᵀ RZX ; rhs = Xᵀy − RZXᵀ cu
  const A = new Float64Array(p * p);
  const rhs = new Float64Array(p);
  for (let a = 0; a < p; a++) {
    let r = cp.Xty[a];
    for (let c = 0; c < q; c++) r -= RZX[c * p + a] * cu[c];
    rhs[a] = r;
    for (let b = 0; b < p; b++) {
      let s = cp.XtX[a * p + b];
      for (let c = 0; c < q; c++) s -= RZX[c * p + a] * RZX[c * p + b];
      A[a * p + b] = s;
    }
  }
  const RX = A.slice();
  const logdetRX = cholLower(RX, p);
  if (!Number.isFinite(logdetRX)) return null;
  const cb = rhs.slice();
  forward(RX, p, cb);
  let r2 = cp.yty;
  for (let c = 0; c < q; c++) r2 -= cu[c] * cu[c];
  for (let a = 0; a < p; a++) r2 -= cb[a] * cb[a];
  if (!(r2 > 0)) return null;
  const nu = reml ? n - p : n;
  let deviance = logdetL + nu * (1 + Math.log((2 * Math.PI * r2) / nu));
  if (reml) deviance += logdetRX;
  const beta = cb.slice();
  backward(RX, p, beta);
  let covUnscaled = new Float64Array(0);
  if (full) {
    covUnscaled = new Float64Array(p * p);
    for (let a = 0; a < p; a++) {
      const e = new Float64Array(p);
      e[a] = 1;
      forward(RX, p, e);
      backward(RX, p, e);
      for (let b = 0; b < p; b++) covUnscaled[b * p + a] = e[b];
    }
  }
  return { deviance, beta, sigma2: r2 / nu, covUnscaled };
}

/**
 * Fit by REML (default) or ML. θ is optimized by Nelder–Mead from several starting points
 * (θ_k = 0, a boundary fit, is allowed and reported as a zero variance: a singular fit).
 */
export function fitCrossedLmm(
  d: CrossedLmmData | CrossProducts,
  opts: { reml?: boolean; starts?: number[][]; maxIter?: number; fast?: boolean; fastStep?: number } = {},
): CrossedLmmFit {
  const cp = 'ZtZ' in d ? d : crossProducts(d);
  const reml = opts.reml ?? true;
  const K = Math.max(...Array.from(cp.colTerm)) + 1;
  let nEval = 0;
  const f = (th: number[]) => {
    nEval++;
    const e = profiledDeviance(cp, th, reml);
    return e ? e.deviance : 1e300;
  };
  const starts = opts.starts ?? (opts.fast ? [new Array(K).fill(0.5)] : [new Array(K).fill(1), new Array(K).fill(0.3), new Array(K).fill(0.05)]);
  let best: { x: number[]; f: number } | null = null;
  for (const s of starts) {
    let r: { x: number[]; f: number };
    if (opts.fast) {
      // simulations: Nelder–Mead stopped once the deviance is stable to 1e-5, then one short restart
      r = nmFast(f, s, opts.fastStep ?? 0.3, opts.maxIter ?? 300);
      r = nmFast(f, r.x.map(Math.abs), 0.05, opts.maxIter ?? 300);
    } else {
      const maxIter = opts.maxIter ?? 2000;
      r = nelderMead(f, s, { step: 0.3, maxIter });
      r = nelderMead(f, r.x.map(Math.abs), { step: 0.03, maxIter });
    }
    if (!best || r.f < best.f) best = r;
  }
  const theta = Float64Array.from((best as { x: number[] }).x, Math.abs);
  // snap tiny relative SDs to the boundary when that does not worsen the fit
  for (let k = 0; k < K; k++) {
    if (theta[k] < 1e-3) {
      const t0 = theta.slice();
      t0[k] = 0;
      const e0 = profiledDeviance(cp, t0, reml);
      const e1 = profiledDeviance(cp, theta, reml);
      if (e0 && e1 && e0.deviance <= e1.deviance + 1e-9) theta[k] = 0;
    }
  }
  const ev = profiledDeviance(cp, theta, reml, true) as Evaluation;
  const p = cp.p;
  const se = new Float64Array(p);
  for (let a = 0; a < p; a++) se[a] = Math.sqrt(ev.sigma2 * ev.covUnscaled[a * p + a]);
  const variances = Float64Array.from(theta, (t) => t * t * ev.sigma2);
  return { beta: ev.beta, se, sigma2: ev.sigma2, variances, theta, deviance: ev.deviance, logLik: -ev.deviance / 2, reml, nEval };
}

/** Nelder–Mead with an absolute stopping rule on the deviance (|f_worst − f_best| < 1e-5 and simplex < 1e-4). */
function nmFast(f: (x: number[]) => number, x0: number[], step: number, maxIter: number): { x: number[]; f: number } {
  const n = x0.length;
  let pts: number[][] = [x0.slice()];
  for (let i = 0; i < n; i++) {
    const p = x0.slice();
    p[i] += step;
    pts.push(p);
  }
  let vals = pts.map(f);
  for (let it = 0; it < maxIter; it++) {
    const order = vals.map((_, i) => i).sort((a, b) => vals[a] - vals[b]);
    pts = order.map((i) => pts[i]);
    vals = order.map((i) => vals[i]);
    let spread = 0;
    for (let i = 1; i <= n; i++) for (let j = 0; j < n; j++) spread = Math.max(spread, Math.abs(Math.abs(pts[i][j]) - Math.abs(pts[0][j])));
    if (vals[n] - vals[0] < 1e-5 && spread < 1e-4) break;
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
      const xc = fr < vals[n] ? at(-0.5) : at(0.5);
      const fc = f(xc);
      if (fc < Math.min(fr, vals[n])) {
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
  return { x: pts[0], f: vals[0] };
}

/** Upper tail of χ²(1) for a likelihood-ratio statistic. */
export function chi2df1Upper(x: number): number {
  if (!(x > 0)) return 1;
  return erfc(Math.sqrt(x / 2));
}

/** Complementary error function (Numerical Recipes' erfcc; relative error < 1.2e-7). */
export function erfc(x: number): number {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const r =
    t *
    Math.exp(
      -z * z -
        1.26551223 +
        t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))),
    );
  return x >= 0 ? r : 2 - r;
}
