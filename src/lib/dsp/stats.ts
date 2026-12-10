/** Small statistics helpers shared by the demos. */

/* Student t distribution via the regularized incomplete beta function (Numerical Recipes style). */
function lgamma(x: number): number {
  const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
  let y = x;
  const tmp = x + 5.5 - (x + 0.5) * Math.log(x + 5.5);
  let ser = 1.000000000190015;
  for (const ci of c) ser += ci / ++y;
  return -tmp + Math.log((2.5066282746310005 * ser) / x);
}
function betacf(a: number, b: number, x: number): number {
  const TINY = 1e-30;
  let c = 1;
  let d = 1 - ((a + b) * x) / (a + 1);
  if (Math.abs(d) < TINY) d = TINY;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= 200; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((a + m2 - 1) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (a + b + m) * x) / ((a + m2) * (a + m2 + 1));
    d = 1 + aa * d;
    if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 3e-12) break;
  }
  return h;
}
export function ibeta(a: number, b: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  return x < (a + 1) / (a + b + 2) ? (bt * betacf(a, b, x)) / a : 1 - (bt * betacf(b, a, 1 - x)) / b;
}
/** Two-sided p-value of a t statistic with df degrees of freedom. */
export const pTwoSided = (t: number, df: number) => ibeta(df / 2, 0.5, df / (df + t * t));
/** Critical |t| for a two-sided test at alpha = .05 (bisection). */
export function tCrit(df: number): number {
  let lo = 0;
  let hi = 50;
  for (let i = 0; i < 80; i++) {
    const mid = (lo + hi) / 2;
    if (pTwoSided(mid, df) > 0.05) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;

/** Two-sample t-test with pooled variance (a − b). */
export function tTestInd(a: number[], b: number[]): { t: number; df: number; p: number } {
  const ma = mean(a);
  const mb = mean(b);
  const ss = a.reduce((s, x) => s + (x - ma) ** 2, 0) + b.reduce((s, x) => s + (x - mb) ** 2, 0);
  const df = a.length + b.length - 2;
  const sp = Math.sqrt(ss / df);
  const t = (ma - mb) / (sp * Math.sqrt(1 / a.length + 1 / b.length));
  return { t, df, p: pTwoSided(t, df) };
}

/** Paired t-test (a − b, same length). */
export function tTestRel(a: number[], b: number[]): { t: number; df: number; p: number } {
  const d = a.map((x, i) => x - b[i]);
  const md = mean(d);
  const sd = Math.sqrt(d.reduce((s, x) => s + (x - md) ** 2, 0) / (d.length - 1));
  const df = d.length - 1;
  const t = md / (sd / Math.sqrt(d.length));
  return { t, df, p: pTwoSided(t, df) };
}
