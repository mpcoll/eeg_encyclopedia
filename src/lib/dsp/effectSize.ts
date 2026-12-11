/**
 * Effect sizes, their confidence intervals and power for one-sample / paired designs, and the
 * distributions they need (Student t, noncentral t, normal), without dependencies.
 *
 * Conventions follow Lakens (2013): for paired data, d_z = mean(diff) / sd(diff) and
 * d_av = mean(diff) / ((sd₁ + sd₂) / 2); Hedges' g applies the small-sample correction J(df).
 * Confidence intervals for d_z invert the noncentral t distribution (Steiger & Fouladi): the
 * interval for the noncentrality λ, divided by √n. Power is that of the two-sided one-sample
 * t-test, as statsmodels' TTestPower.
 */

export function lgamma(x: number): number {
  // Lanczos approximation (g = 7, n = 9), accurate to ~1e-15 for x > 0
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  x -= 1;
  let a = c[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += c[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

function betacf(a: number, b: number, x: number): number {
  const MAXIT = 500;
  const EPS = 1e-15;
  const FPMIN = 1e-300;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= MAXIT; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

/** Regularized incomplete beta I_x(a, b). */
export function incBeta(a: number, b: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  return x < (a + 1) / (a + b + 2) ? (bt * betacf(a, b, x)) / a : 1 - (bt * betacf(b, a, 1 - x)) / b;
}

/** Standard normal CDF (via erfc with W. J. Cody's high-precision rational approximation). */
export function normCdf(z: number): number {
  return 0.5 * erfcPrecise(-z / Math.SQRT2);
}

/** erfc to ~1e-15 relative (Numerical Recipes' Chebyshev erfccheb, 3rd ed.). */
export function erfcPrecise(x: number): number {
  const cof = [-1.3026537197817094, 6.4196979235649026e-1, 1.9476473204185836e-2, -9.561514786808631e-3, -9.46595344482036e-4, 3.66839497852761e-4, 4.2523324806907e-5, -2.0278578112534e-5, -1.624290004647e-6, 1.30365583558e-6, 1.5626441722e-8, -8.5238095915e-8, 6.529054439e-9, 5.059343495e-9, -9.91364156e-10, -2.27365122e-10, 9.6467911e-11, 2.394038e-12, -6.886027e-12, 8.94487e-13, 3.13092e-13, -1.12708e-13, 3.81e-16, 7.106e-15, -1.523e-15, -9.4e-17, 1.21e-16, -2.8e-17];
  const erfccheb = (z: number) => {
    let d = 0;
    let dd = 0;
    const t = 2 / (2 + z);
    const ty = 4 * t - 2;
    for (let j = cof.length - 1; j > 0; j--) {
      const tmp = d;
      d = ty * d - dd + cof[j];
      dd = tmp;
    }
    return t * Math.exp(-z * z + 0.5 * (cof[0] + ty * d) - dd);
  };
  return x >= 0 ? erfccheb(x) : 2 - erfccheb(-x);
}

/** Inverse standard normal CDF (Acklam's algorithm with one Halley refinement step). */
export function normQuantile(p: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  let x: number;
  if (p < 0.02425) {
    const q = Math.sqrt(-2 * Math.log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p > 1 - 0.02425) {
    const q = Math.sqrt(-2 * Math.log(1 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else {
    const q = p - 0.5;
    const r = q * q;
    x = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  const e = normCdf(x) - p;
  const u = e * Math.sqrt(2 * Math.PI) * Math.exp((x * x) / 2);
  return x - u / (1 + (x * u) / 2);
}

/** Student t CDF. */
export function tCdf(t: number, df: number): number {
  const x = df / (df + t * t);
  const tail = 0.5 * incBeta(df / 2, 0.5, x);
  return t >= 0 ? 1 - tail : tail;
}

/** Student t quantile (bisection on the CDF, then Newton polishing). */
export function tQuantileP(p: number, df: number): number {
  if (p === 0.5) return 0;
  let lo = -1e3;
  let hi = 1e3;
  for (let i = 0; i < 200; i++) {
    const mid = (lo + hi) / 2;
    if (tCdf(mid, df) < p) lo = mid;
    else hi = mid;
    if (hi - lo < 1e-13 * Math.max(1, Math.abs(mid))) break;
  }
  return (lo + hi) / 2;
}

/**
 * Noncentral t CDF, P(T ≤ t) for T ~ t(df, λ): Lenth's (1989) algorithm AS 243.
 */
export function nctCdf(t: number, df: number, ncp: number): number {
  const neg = t < 0;
  const tt = neg ? -t : t;
  const del = neg ? -ncp : ncp;
  let tnc = 0;
  const x = (tt * tt) / (tt * tt + df);
  if (x > 0) {
    const lambda = del * del;
    let p = 0.5 * Math.exp(-0.5 * lambda);
    let q = Math.sqrt(2 / Math.PI) * p * del;
    let s = 0.5 - p;
    if (s < 1e-7) s = -0.5 * Math.expm1(-0.5 * lambda); // precision for small λ
    let a = 0.5;
    const b = 0.5 * df;
    const rxb = Math.pow(1 - x, b);
    const albeta = lgamma(a) + lgamma(b) - lgamma(a + b);
    let xodd = incBeta(a, b, x);
    let godd = 2 * rxb * Math.exp(a * Math.log(x) - albeta);
    let xeven = 1 - rxb;
    let geven = b * x * rxb;
    tnc = p * xodd + q * xeven;
    let en = 1;
    for (;;) {
      a += 1;
      xodd -= godd;
      xeven -= geven;
      godd *= (x * (a + b - 1)) / a;
      geven *= (x * (a + b - 0.5)) / (a + 0.5);
      p *= lambda / (2 * en);
      q *= lambda / (2 * en + 1);
      s -= p;
      en += 1;
      tnc += p * xodd + q * xeven;
      const errbd = 2 * s * (xodd - godd);
      if (!(errbd > 1e-13) || en > 5000) break;
    }
  }
  tnc += normCdf(-del);
  if (neg) tnc = 1 - tnc;
  return Math.min(1, Math.max(0, tnc));
}

/** Two-sided power of the one-sample (paired) t-test with effect size d and n observations. */
export function powerOneSample(d: number, n: number, alpha = 0.05): number {
  const df = n - 1;
  const tc = tQuantileP(1 - alpha / 2, df);
  const ncp = d * Math.sqrt(n);
  return 1 - nctCdf(tc, df, ncp) + nctCdf(-tc, df, ncp);
}

/** Smallest (real-valued) n reaching the target power, by bisection; statsmodels' solve_power. */
export function nForPower(d: number, power: number, alpha = 0.05): number {
  if (d === 0) return Infinity;
  let lo = 2;
  let hi = 2;
  while (powerOneSample(Math.abs(d), hi, alpha) < power) {
    hi *= 2;
    if (hi > 1e7) return Infinity;
  }
  for (let i = 0; i < 100; i++) {
    const mid = (lo + hi) / 2;
    if (powerOneSample(Math.abs(d), mid, alpha) < power) lo = mid;
    else hi = mid;
    if (hi - lo < 1e-9) break;
  }
  return (lo + hi) / 2;
}

/** Small-sample correction J(df) of Hedges' g. */
export function hedgesJ(df: number): number {
  return Math.exp(lgamma(df / 2) - 0.5 * Math.log(df / 2) - lgamma((df - 1) / 2));
}

export interface PairedEffect {
  n: number;
  meanDiff: number;
  sdDiff: number;
  sd1: number;
  sd2: number;
  r: number;
  t: number;
  df: number;
  p: number;
  dz: number;
  dav: number;
  /** Hedges-corrected d_av (g_av, Lakens 2013). */
  gav: number;
  /** d_rm = d_z √(2(1 − r)). */
  drm: number;
  partialEta2: number;
  /** 95% CI of the mean difference (in the data's units). */
  ciMean: [number, number];
  /** 95% CI of d_z (noncentral t). */
  ciDz: [number, number];
}

function meanSd(x: ArrayLike<number>): [number, number] {
  const n = x.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += x[i];
  m /= n;
  let v = 0;
  for (let i = 0; i < n; i++) v += (x[i] - m) ** 2;
  return [m, Math.sqrt(v / (n - 1))];
}

/** Confidence interval for the noncentrality of a t statistic, by inverting the noncentral t CDF. */
export function ncpInterval(t: number, df: number, level = 0.95): [number, number] {
  const a = (1 - level) / 2;
  const solve = (target: number) => {
    // nctCdf(t; df, λ) decreases in λ
    let lo = t - 50;
    let hi = t + 50;
    for (let i = 0; i < 200; i++) {
      const mid = (lo + hi) / 2;
      if (nctCdf(t, df, mid) > target) lo = mid;
      else hi = mid;
      if (hi - lo < 1e-10) break;
    }
    return (lo + hi) / 2;
  };
  return [solve(1 - a), solve(a)];
}

/** Paired effect sizes (condition 1 − condition 2) from per-participant values. */
export function pairedEffect(x1: ArrayLike<number>, x2: ArrayLike<number>, level = 0.95): PairedEffect {
  const n = x1.length;
  const diff = Array.from(x1, (v, i) => v - x2[i]);
  const [meanDiff, sdDiff] = meanSd(diff);
  const [m1, sd1] = meanSd(x1);
  const [m2, sd2] = meanSd(x2);
  let cov = 0;
  for (let i = 0; i < n; i++) cov += (x1[i] - m1) * (x2[i] - m2);
  const r = cov / (n - 1) / (sd1 * sd2);
  const df = n - 1;
  const t = meanDiff / (sdDiff / Math.sqrt(n));
  const p = 2 * (1 - tCdf(Math.abs(t), df));
  const dz = meanDiff / sdDiff;
  const dav = meanDiff / ((sd1 + sd2) / 2);
  const tc = tQuantileP(1 - (1 - level) / 2, df);
  const se = sdDiff / Math.sqrt(n);
  const [l0, l1] = ncpInterval(t, df, level);
  return {
    n,
    meanDiff,
    sdDiff,
    sd1,
    sd2,
    r,
    t,
    df,
    p,
    dz,
    dav,
    gav: dav * hedgesJ(df),
    drm: dz * Math.sqrt(2 * (1 - r)),
    partialEta2: (t * t) / (t * t + df),
    ciMean: [meanDiff - tc * se, meanDiff + tc * se],
    ciDz: [l0 / Math.sqrt(n), l1 / Math.sqrt(n)],
  };
}
