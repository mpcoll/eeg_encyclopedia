/**
 * A toy family of z-tests for the fdr-bonferroni page: m tests, the first k of which carry a true
 * effect (z drawn around delta), the rest null (z around 0). Two-sided p-values, the rank thresholds
 * of each correction, and their familywise error rate, false discovery rate and power over many
 * simulated experiments. Corrections from massUnivariate.correctP (statsmodels conventions).
 * Reference values: data/scripts/make_fdr_toy_fixtures.py.
 */
import { correctP, type CorrectionMethod } from './massUnivariate';
import { normCdf } from './effectSize';
import { gaussian, rng } from './random';

export type Procedure = Exclude<CorrectionMethod, never>;
export const PROCEDURES: Procedure[] = ['none', 'bonferroni', 'holm', 'fdr_bh', 'fdr_by'];

export interface Family {
  m: number;
  /** Tests with a true effect: indices 0 … k − 1. */
  k: number;
  /** Mean z of a true effect. */
  delta: number;
}

/** Two-sided p-value of a z statistic. */
export const pTwoSided = (z: number) => Math.min(1, 2 * normCdf(-Math.abs(z)));

/** z statistics of one experiment, drawn in order from a shared gaussian stream. */
export function drawZ(f: Family, g: () => number): Float64Array {
  const z = new Float64Array(f.m);
  for (let i = 0; i < f.m; i++) z[i] = (i < f.k ? f.delta : 0) + g();
  return z;
}

/** One experiment from its own seed: z, two-sided p and the true-effect flags. */
export function experiment(f: Family, seed: number): { z: Float64Array; p: Float64Array; isTrue: Uint8Array } {
  const z = drawZ(f, gaussian(rng(seed)));
  const p = Float64Array.from(z, pTwoSided);
  const isTrue = Uint8Array.from({ length: f.m }, (_, i) => (i < f.k ? 1 : 0));
  return { z, p, isTrue };
}

/**
 * The threshold each procedure compares the p-value of rank i (1-based, smallest first) with.
 * Bonferroni and none are flat; Holm steps down (α/(m − i + 1)) and stops at the first p above its
 * line; BH (iα/m) and BY (iα/(m·Σ1/j)) step up: every p up to the largest rank below the line is
 * declared, even those above it.
 */
export function rankThreshold(proc: Procedure, i: number, m: number, alpha: number): number {
  switch (proc) {
    case 'none':
      return alpha;
    case 'bonferroni':
      return alpha / m;
    case 'holm':
      return alpha / (m - i + 1);
    case 'fdr_bh':
      return (i * alpha) / m;
    case 'fdr_by':
      return (i * alpha) / (m * harmonic(m));
  }
}

export function harmonic(m: number): number {
  let s = 0;
  for (let j = 1; j <= m; j++) s += 1 / j;
  return s;
}

export interface Outcome {
  /** Declared significant. */
  R: number;
  /** Of which null (false discoveries). */
  V: number;
}

export function outcome(p: ArrayLike<number>, isTrue: ArrayLike<number>, proc: Procedure, alpha: number): Outcome {
  const { reject } = correctP(p, proc, alpha);
  let R = 0;
  let V = 0;
  for (let i = 0; i < reject.length; i++)
    if (reject[i]) {
      R++;
      if (!isTrue[i]) V++;
    }
  return { R, V };
}

export interface Rates {
  /** P(V ≥ 1). */
  fwer: number;
  /** E[V / R], with V / R = 0 when R = 0. */
  fdr: number;
  /** E[(R − V) / k]: the share of true effects found (NaN when k = 0). */
  power: number;
  /** E[R]. */
  meanR: number;
}

/** Error rates of every procedure over nExp experiments drawn from one gaussian stream. */
export function errorRates(f: Family, nExp: number, alpha: number, seed: number): Record<Procedure, Rates> {
  const g = gaussian(rng(seed));
  const isTrue = Uint8Array.from({ length: f.m }, (_, i) => (i < f.k ? 1 : 0));
  const acc = Object.fromEntries(PROCEDURES.map((q) => [q, { fwer: 0, fdr: 0, power: 0, meanR: 0 }])) as Record<Procedure, Rates>;
  const p = new Float64Array(f.m);
  for (let e = 0; e < nExp; e++) {
    const z = drawZ(f, g);
    for (let i = 0; i < f.m; i++) p[i] = pTwoSided(z[i]);
    for (const q of PROCEDURES) {
      const { R, V } = outcome(p, isTrue, q, alpha);
      const a = acc[q];
      if (V > 0) a.fwer++;
      if (R > 0) a.fdr += V / R;
      a.power += f.k > 0 ? (R - V) / f.k : 0;
      a.meanR += R;
    }
  }
  for (const q of PROCEDURES) {
    const a = acc[q];
    a.fwer /= nExp;
    a.fdr /= nExp;
    a.power = f.k > 0 ? a.power / nExp : NaN;
    a.meanR /= nExp;
  }
  return acc;
}
