/**
 * Bayes factors and posteriors for the one-sample / paired t-test.
 *
 * jzsBf10 is the JZS Bayes factor of Rouder et al. (2009): δ ~ Cauchy(0, r) under H1, Jeffreys
 * prior on σ, written as a one-dimensional integral over g (δ | g ~ N(0, g r²), g ~ InvGamma(½, ½)).
 * It is the integral pingouin.bayesfactor_ttest and the BayesFactor R package evaluate. We integrate
 * over u = log g with the trapezoid rule in log space, so that Bayes factors of 1e30 do not overflow.
 *
 * deltaPosterior evaluates the posterior of the standardized effect δ on a grid: likelihood
 * = noncentral t density of the observed t with noncentrality δ√n, prior = Cauchy(0, r).
 */
import { lgamma, nctCdf, tCdf } from './effectSize';

export interface BfOptions {
  /** Step in u = log g (default 0.02). */
  step?: number;
  uMin?: number;
  uMax?: number;
}

/** log BF10 of the JZS one-sample / paired t-test for statistic t with n observations, prior scale r. */
export function jzsLogBf10(t: number, n: number, r = Math.SQRT1_2, opt: BfOptions = {}): number {
  const df = n - 1;
  const step = opt.step ?? 0.02;
  const uMin = opt.uMin ?? -12;
  const uMax = opt.uMax ?? 30;
  const r2 = r * r;
  const t2 = t * t;
  const logNull = (-(df + 1) / 2) * Math.log1p(t2 / df);
  const nPts = Math.ceil((uMax - uMin) / step) + 1;
  const logs = new Float64Array(nPts);
  let mx = -Infinity;
  for (let k = 0; k < nPts; k++) {
    const u = uMin + k * step;
    const g = Math.exp(u);
    const a = 1 + n * g * r2;
    // integrand in g times dg/du = g
    const lf =
      -0.5 * Math.log(a) -
      ((df + 1) / 2) * Math.log1p(t2 / (a * df)) -
      0.5 * Math.log(2 * Math.PI) -
      1.5 * u -
      1 / (2 * g) +
      u;
    logs[k] = lf;
    if (lf > mx) mx = lf;
  }
  let s = 0;
  for (let k = 0; k < nPts; k++) s += (k === 0 || k === nPts - 1 ? 0.5 : 1) * Math.exp(logs[k] - mx);
  return mx + Math.log(s * step) - logNull;
}

export function jzsBf10(t: number, n: number, r = Math.SQRT1_2, opt: BfOptions = {}): number {
  return Math.exp(jzsLogBf10(t, n, r, opt));
}

/** Student t density. */
export function tPdf(x: number, df: number): number {
  return Math.exp(lgamma((df + 1) / 2) - lgamma(df / 2) - 0.5 * Math.log(df * Math.PI) - ((df + 1) / 2) * Math.log1p((x * x) / df));
}

/** Noncentral t density (scipy's identity, exact for t ≠ 0). */
export function nctPdf(x: number, df: number, ncp: number): number {
  if (Math.abs(x) < 1e-8) {
    return Math.exp(lgamma((df + 1) / 2) - lgamma(df / 2) - 0.5 * Math.log(df * Math.PI) - 0.5 * ncp * ncp);
  }
  const v = (df / x) * (nctCdf(x * Math.sqrt(1 + 2 / df), df + 2, ncp) - nctCdf(x, df, ncp));
  return Math.max(0, v);
}

export interface DeltaPosterior {
  delta: Float64Array;
  /** Posterior density on the grid (integrates to 1). */
  density: Float64Array;
  /** Prior density on the grid. */
  prior: Float64Array;
  median: number;
  /** Equal-tailed credible interval. */
  ci: [number, number];
  /** P(|δ| < rope). */
  pRope: number;
  /** BF10 obtained by integrating likelihood × prior (cross-check of jzsBf10). */
  bf10: number;
}

/** Posterior of δ under a Cauchy(0, r) prior, given a one-sample t statistic. */
export function deltaPosterior(t: number, n: number, r = Math.SQRT1_2, rope = 0.1, level = 0.95, nGrid = 801): DeltaPosterior {
  const df = n - 1;
  const dHat = t / Math.sqrt(n);
  const half = Math.max(1.5, Math.abs(dHat) + 8 / Math.sqrt(n));
  const lo = dHat - half;
  const hi = dHat + half;
  const h = (hi - lo) / (nGrid - 1);
  const delta = new Float64Array(nGrid);
  const like = new Float64Array(nGrid);
  const prior = new Float64Array(nGrid);
  for (let k = 0; k < nGrid; k++) {
    const d = lo + k * h;
    delta[k] = d;
    like[k] = nctPdf(t, df, d * Math.sqrt(n));
    prior[k] = 1 / (Math.PI * r * (1 + (d / r) ** 2));
  }
  const post = new Float64Array(nGrid);
  let z = 0;
  for (let k = 0; k < nGrid; k++) {
    post[k] = like[k] * prior[k];
    z += (k === 0 || k === nGrid - 1 ? 0.5 : 1) * post[k] * h;
  }
  // prior mass outside the grid contributes ≈ 0 likelihood when the grid covers the likelihood
  const bf10 = z / tPdf(t, df);
  const density = post.map((v) => v / z);
  const cdf = new Float64Array(nGrid);
  for (let k = 1; k < nGrid; k++) cdf[k] = cdf[k - 1] + 0.5 * (density[k] + density[k - 1]) * h;
  const q = (p: number) => {
    for (let k = 1; k < nGrid; k++) {
      if (cdf[k] >= p) {
        const f = (p - cdf[k - 1]) / (cdf[k] - cdf[k - 1] || 1);
        return delta[k - 1] + f * h;
      }
    }
    return delta[nGrid - 1];
  };
  let pRope = 0;
  for (let k = 1; k < nGrid; k++) {
    const a = delta[k - 1];
    const b = delta[k];
    if (b <= -rope || a >= rope) continue;
    const aa = Math.max(a, -rope);
    const bb = Math.min(b, rope);
    pRope += ((density[k - 1] + density[k]) / 2) * (bb - aa);
  }
  const a = (1 - level) / 2;
  return { delta, density, prior, median: q(0.5), ci: [q(a), q(1 - a)], pRope, bf10 };
}

/**
 * Posterior of the mean difference µ (in data units) under the Jeffreys prior p(µ, σ) ∝ 1/σ:
 * µ | data ~ x̄ + (s/√n) t_{n−1}. Returns the credible interval and P(|µ| < rope).
 */
export function meanPosterior(mean: number, sd: number, n: number, rope: number, level = 0.95): { ci: [number, number]; pRope: number; scale: number } {
  const df = n - 1;
  const scale = sd / Math.sqrt(n);
  const a = (1 - level) / 2;
  // quantile by bisection on tCdf
  const tq = (p: number) => {
    let lo = -1e3;
    let hi = 1e3;
    for (let i = 0; i < 200; i++) {
      const m = (lo + hi) / 2;
      if (tCdf(m, df) < p) lo = m;
      else hi = m;
    }
    return (lo + hi) / 2;
  };
  const pRope = tCdf((rope - mean) / scale, df) - tCdf((-rope - mean) / scale, df);
  return { ci: [mean + tq(a) * scale, mean + tq(1 - a) * scale], pRope, scale };
}

/** One-sample t statistic of a vector. */
export function tStat(x: ArrayLike<number>, n = x.length): number {
  let m = 0;
  for (let i = 0; i < n; i++) m += x[i];
  m /= n;
  let v = 0;
  for (let i = 0; i < n; i++) v += (x[i] - m) ** 2;
  v /= n - 1;
  return m / Math.sqrt(v / n);
}
