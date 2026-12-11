/**
 * Small studies and inflated effects: power, type S (sign) and type M (magnitude, exaggeration
 * ratio) errors of a design (Gelman & Carlin, 2014), and simulated literatures of two-group studies.
 * Tested against scipy (src/lib/dsp/__tests__/smallStudies.test.ts).
 */
import { gaussian } from './random';
import { pTwoSided, tCrit } from './stats';

/** Standard normal density. */
export const phi = (z: number) => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);

/** Standard normal CDF (erfc-based, |error| < 1.2e-7). */
export function Phi(z: number): number {
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.5 * x);
  const erfc =
    t *
    Math.exp(
      -x * x -
        1.26551223 +
        t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))),
    );
  return z >= 0 ? 1 - erfc / 2 : erfc / 2;
}

/** Two-sided normal critical value for alpha = .05. */
export const Z_CRIT = 1.959963984540054;

export interface DesignErrors {
  /** Probability that the estimate is significant (either direction). */
  power: number;
  /** Probability that a significant estimate has the wrong sign. */
  typeS: number;
  /** Expected |estimate| ÷ true effect among significant estimates (exaggeration ratio). */
  typeM: number;
}

/**
 * Design analysis with a normal sampling distribution: the estimate is N(D, s²) and is significant
 * when |estimate| > zCrit·s. Closed form of Gelman & Carlin's (2014) retrodesign (D > 0).
 */
export function designErrors(D: number, s: number, zCrit = Z_CRIT): DesignErrors {
  const mu = D / s;
  const pHi = 1 - Phi(zCrit - mu);
  const pLo = Phi(-zCrit - mu);
  const power = pHi + pLo;
  // E[|Z|; Z > c] and E[|Z|; Z < −c] for Z ~ N(mu, 1)
  const eHi = mu * pHi + phi(zCrit - mu);
  const eLo = phi(zCrit + mu) - mu * pLo;
  return { power, typeS: pLo / power, typeM: (eHi + eLo) / (power * mu) };
}

/** Standard error of Cohen's d for two groups of n (large-sample approximation, ignoring the d² term). */
export const seD = (n: number) => Math.sqrt(2 / n);

export interface Study {
  /** Participants per group. */
  n: number;
  /** Observed Cohen's d (pooled SD). */
  d: number;
  t: number;
  p: number;
  /** Approximate standard error of d: √(2/n + d²/(4n)). */
  se: number;
}

/** One two-group study with n per group, standardized true difference D, and score reliability rel. */
export function simulateStudy(n: number, D: number, rel: number, rand: () => number): Study {
  const g = gaussian(rand);
  const dObs = D * Math.sqrt(rel); // unreliable scores shrink the standardized difference
  let s1 = 0;
  let s2 = 0;
  let q1 = 0;
  let q2 = 0;
  for (let i = 0; i < n; i++) {
    const a = g() + dObs;
    const b = g();
    s1 += a;
    s2 += b;
    q1 += a * a;
    q2 += b * b;
  }
  const m1 = s1 / n;
  const m2 = s2 / n;
  const v = (q1 - n * m1 * m1 + (q2 - n * m2 * m2)) / (2 * n - 2);
  const d = (m1 - m2) / Math.sqrt(v);
  const t = d * Math.sqrt(n / 2);
  return { n, d, t, p: pTwoSided(t, 2 * n - 2), se: Math.sqrt(2 / n + (d * d) / (4 * n)) };
}

/** A literature of studies whose group sizes are spread log-uniformly between nMin and nMax. */
export function simulateLiterature(count: number, nMin: number, nMax: number, D: number, rel: number, rand: () => number): Study[] {
  const out: Study[] = [];
  for (let k = 0; k < count; k++) {
    const n = Math.round(Math.exp(Math.log(nMin) + rand() * (Math.log(nMax) - Math.log(nMin))));
    out.push(simulateStudy(n, D, rel, rand));
  }
  return out;
}

/** The smallest |d| that reaches p < .05 with n per group (two-sided t-test). */
export const criticalD = (n: number) => tCrit(2 * n - 2) * Math.sqrt(2 / n);

/** Fixed-effect (inverse-variance) meta-analytic mean of d. */
export function fixedEffectMean(studies: Study[]): { mean: number; se: number } {
  let sw = 0;
  let swd = 0;
  for (const s of studies) {
    const w = 1 / (s.se * s.se);
    sw += w;
    swd += w * s.d;
  }
  return { mean: swd / sw, se: Math.sqrt(1 / sw) };
}

/** Egger's regression test for funnel asymmetry: regress d/se on 1/se; the intercept measures asymmetry. */
export function eggerIntercept(studies: Study[]): { intercept: number; slope: number } {
  const x = studies.map((s) => 1 / s.se);
  const y = studies.map((s) => s.d / s.se);
  const n = x.length;
  const mx = x.reduce((a, b) => a + b, 0) / n;
  const my = y.reduce((a, b) => a + b, 0) / n;
  let sxy = 0;
  let sxx = 0;
  for (let i = 0; i < n; i++) {
    sxy += (x[i] - mx) * (y[i] - my);
    sxx += (x[i] - mx) ** 2;
  }
  const slope = sxy / sxx;
  return { intercept: my - slope * mx, slope };
}
