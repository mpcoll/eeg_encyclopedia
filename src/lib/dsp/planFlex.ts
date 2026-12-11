/**
 * How a loosely specified analysis plan inflates false positives, on null data that keep the real
 * dependence between analysis paths. Used by the demo on reporting/open-science.
 *
 * Start from the N170 multiverse (src/lib/dsp/multiverse.ts): one score per participant for each of the
 * 576 specifications. Centre every specification's scores on zero (the null hypothesis is then true for
 * all of them) and flip the sign of each participant's scores at random, the same flip for every
 * specification, as a sign-flip permutation does. Each draw is one null study, and the correlation
 * between paths is that of the real data. A plan fixes some choices and leaves others open; the analyst
 * who reports the best of the open paths finds an effect whenever any of them reaches p < .05.
 *
 * Mirrored in Python (with the same random numbers) by data/scripts/make_open_science_fixtures.py and
 * tested in src/lib/dsp/__tests__/planFlex.test.ts.
 */
import { MV_KEYS, type MvChoiceKey, type MvResult, type MvSpec } from './multiverse';
import { rng } from './random';
import { tCrit } from './stats';

/**
 * Indices of the specifications a plan allows: the fixed choices as in `plan`, the open ones free. The
 * plan's own specification comes first.
 */
export function allowedPaths(res: MvResult[], open: ReadonlySet<MvChoiceKey>, plan: MvSpec): number[] {
  const out: number[] = [];
  let own = -1;
  res.forEach((r, i) => {
    if (!MV_KEYS.every((k) => open.has(k) || r[k] === plan[k])) return;
    if (MV_KEYS.every((k) => r[k] === plan[k])) own = i;
    else out.push(i);
  });
  return own >= 0 ? [own, ...out] : out;
}

export interface CenteredScores {
  /** c[spec][subject]: the scores minus their mean over participants. */
  c: Float64Array[];
  /** Sum of squares of c for each specification (unchanged by sign flips). */
  ss: Float64Array;
  n: number;
}

export function centerScores(res: MvResult[]): CenteredScores {
  const n = res[0]?.scores.length ?? 0;
  const c = res.map((r) => {
    const m = r.scores.reduce((a, b) => a + b, 0) / n;
    return Float64Array.from(r.scores, (v) => v - m);
  });
  const ss = Float64Array.from(c, (x) => x.reduce((a, v) => a + v * v, 0));
  return { c, ss, n };
}

/**
 * The random sign flips: flips[sim][subject] = ±1, drawn with mulberry32(seed), one draw per subject in
 * order, −1 when the draw is below 0.5.
 */
export function signFlips(nSim: number, n: number, seed: number): Int8Array[] {
  const r = rng(seed);
  const out: Int8Array[] = [];
  for (let s = 0; s < nSim; s++) {
    const f = new Int8Array(n);
    for (let i = 0; i < n; i++) f[i] = r() < 0.5 ? -1 : 1;
    out.push(f);
  }
  return out;
}

export interface FlexResult {
  /** Number of paths the plan allows. */
  nPaths: number;
  /** Share of null studies in which at least one allowed path reaches p < .05 (two-sided). */
  fpr: number;
  /** Share of null studies in which the first allowed path (the registered one when nothing is open) is significant. */
  fprSingle: number;
  /** What the rate would be if the allowed paths were independent tests: 1 − 0.95^k. */
  fprIndependent: number;
  /** Mean number of significant paths in the null studies that found at least one. */
  meanHits: number;
}

/**
 * Sign-flip null studies. With x = f ⊙ c, the mean is (f·c)/n and, because f² = 1, the sum of squares is
 * that of c, so t = m / sqrt((ss − n m²) / (n − 1) / n).
 */
export function flexFpr(cs: CenteredScores, paths: number[], flips: Int8Array[], alpha = 0.05): FlexResult {
  if (alpha !== 0.05) throw new Error('only alpha = .05 is implemented');
  const { c, ss, n } = cs;
  const crit = tCrit(n - 1);
  let any = 0;
  let single = 0;
  let hitsSum = 0;
  for (const f of flips) {
    let hits = 0;
    for (let k = 0; k < paths.length; k++) {
      const x = c[paths[k]];
      let dot = 0;
      for (let i = 0; i < n; i++) dot += f[i] * x[i];
      const m = dot / n;
      const varr = Math.max((ss[paths[k]] - n * m * m) / (n - 1), 1e-300);
      const t = m / Math.sqrt(varr / n);
      if (Math.abs(t) > crit) {
        hits++;
        if (k === 0) single++;
      }
    }
    if (hits > 0) {
      any++;
      hitsSum += hits;
    }
  }
  const nSim = flips.length;
  return {
    nPaths: paths.length,
    fpr: any / nSim,
    fprSingle: single / nSim,
    fprIndependent: 1 - Math.pow(1 - alpha, paths.length),
    meanHits: any ? hitsSum / any : 0,
  };
}
