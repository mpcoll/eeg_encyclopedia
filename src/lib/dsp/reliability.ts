/**
 * Reliability of EEG scores: standardized measurement error (SME), split-half reliability with
 * the Spearman–Brown correction (fixed and permutation splits), Cronbach's alpha, intraclass
 * correlations and the attenuation of correlations. Tested against numpy and pingouin
 * (src/lib/dsp/__tests__/reliability.test.ts, fixtures from data/scripts/make_stats_z_fixtures.py).
 */

export const mean = (x: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i];
  return s / x.length;
};

/** Sample variance (ddof = 1). */
export function variance(x: ArrayLike<number>): number {
  const m = mean(x);
  let s = 0;
  for (let i = 0; i < x.length; i++) s += (x[i] - m) ** 2;
  return s / (x.length - 1);
}

export const sd = (x: ArrayLike<number>) => Math.sqrt(variance(x));

export function pearson(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const ma = mean(a);
  const mb = mean(b);
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (let i = 0; i < a.length; i++) {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) ** 2;
    sbb += (b[i] - mb) ** 2;
  }
  return sab / Math.sqrt(saa * sbb);
}

/** Spearman–Brown: reliability of a score made k times longer, from reliability r. */
export const spearmanBrown = (r: number, k = 2) => (k * r) / (1 + (k - 1) * r);

/** Analytic SME of a mean-amplitude score: SD of the single-trial mean amplitudes ÷ √N (Luck et al., 2021). */
export const smeMean = (trialValues: ArrayLike<number>) => sd(trialValues) / Math.sqrt(trialValues.length);

/** Analytic SME of a difference of two mean amplitudes from independent trial sets. */
export const smeDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.sqrt(smeMean(a) ** 2 + smeMean(b) ** 2);

/** Root mean square (Luck et al. aggregate SMEs over participants with the RMS). */
export const rms = (x: ArrayLike<number>) => Math.sqrt(mean(Array.from(x, (v) => v * v)));

/**
 * Bootstrapped SME of any score computed from an average waveform: resample each condition's trials
 * with replacement, average, score, and take the SD of the bootstrap scores.
 */
export function bootstrapSme(
  conds: Float64Array[][],
  score: (averages: Float64Array[]) => number,
  nBoot: number,
  rand: () => number,
): number {
  const vals: number[] = [];
  for (let b = 0; b < nBoot; b++) {
    const avgs = conds.map((trials) => {
      const n = trials.length;
      const avg = new Float64Array(trials[0].length);
      for (let k = 0; k < n; k++) {
        const t = trials[Math.floor(rand() * n)];
        for (let i = 0; i < avg.length; i++) avg[i] += t[i];
      }
      for (let i = 0; i < avg.length; i++) avg[i] /= n;
      return avg;
    });
    vals.push(score(avgs));
  }
  return sd(vals);
}

/** Fisher–Yates shuffle of 0..n-1. */
export function permutation(n: number, rand: () => number): number[] {
  const p = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [p[i], p[j]] = [p[j], p[i]];
  }
  return p;
}

/**
 * One participant's trial-level values for each condition. The score of a set of trials is the mean
 * of condition A, minus the mean of condition B when B is given (a difference score).
 */
export interface TrialScores {
  a: ArrayLike<number>;
  b?: ArrayLike<number>;
}

function halfScores(s: TrialScores, split: (n: number) => [number[], number[]]): [number, number] {
  const part = (x: ArrayLike<number>) => {
    const [i1, i2] = split(x.length);
    let s1 = 0;
    let s2 = 0;
    for (const i of i1) s1 += x[i];
    for (const i of i2) s2 += x[i];
    return [s1 / i1.length, s2 / i2.length];
  };
  const [a1, a2] = part(s.a);
  if (!s.b) return [a1, a2];
  const [b1, b2] = part(s.b);
  return [a1 - b1, a2 - b2];
}

/** Odd–even split-half reliability (trials 0, 2, 4… vs 1, 3, 5…), Spearman–Brown corrected. */
export function oddEvenReliability(subjects: TrialScores[]): { r: number; rSB: number } {
  const split = (n: number): [number[], number[]] => {
    const odd: number[] = [];
    const even: number[] = [];
    for (let i = 0; i < n; i++) (i % 2 === 0 ? odd : even).push(i);
    return [odd, even];
  };
  const h = subjects.map((s) => halfScores(s, split));
  const r = pearson(
    h.map((x) => x[0]),
    h.map((x) => x[1]),
  );
  return { r, rSB: spearmanBrown(r) };
}

/**
 * Permutation split-half reliability (Parsons et al., 2019): many random splits of each
 * participant's trials into halves; for each split, the Spearman–Brown corrected correlation of the
 * half scores across participants. Returns the mean and the 2.5th and 97.5th percentiles.
 */
export function permutationSplitHalf(
  subjects: TrialScores[],
  nSplits: number,
  rand: () => number,
): { estimate: number; lo: number; hi: number; values: number[] } {
  const split = (n: number): [number[], number[]] => {
    const p = permutation(n, rand);
    const h = Math.floor(n / 2);
    return [p.slice(0, h), p.slice(h, 2 * h)];
  };
  const values: number[] = [];
  for (let k = 0; k < nSplits; k++) {
    const h = subjects.map((s) => halfScores(s, split));
    values.push(
      spearmanBrown(
        pearson(
          h.map((x) => x[0]),
          h.map((x) => x[1]),
        ),
      ),
    );
  }
  const sorted = [...values].sort((x, y) => x - y);
  const q = (p: number) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(p * (sorted.length - 1))))];
  return { estimate: mean(values), lo: q(0.025), hi: q(0.975), values };
}

/** Reliability implied by the SMEs: 1 − mean(SME²) ÷ variance of the observed scores. */
export const smeReliability = (scores: ArrayLike<number>, smes: ArrayLike<number>) =>
  1 - mean(Array.from(smes, (v) => v * v)) / variance(scores);

/** Cronbach's alpha of an n (participants) × k (items or parcels) matrix. */
export function cronbachAlpha(x: number[][]): number {
  const k = x[0].length;
  let sumItemVar = 0;
  for (let j = 0; j < k; j++) sumItemVar += variance(x.map((row) => row[j]));
  const totalVar = variance(x.map((row) => row.reduce((s, v) => s + v, 0)));
  return (k / (k - 1)) * (1 - sumItemVar / totalVar);
}

export interface IccResult {
  /** One-way random effects, single and average measures (Shrout & Fleiss ICC(1,1), ICC(1,k)). */
  icc1: number;
  icc1k: number;
  /** Two-way random effects, absolute agreement (ICC(2,1), ICC(2,k)). */
  icc2: number;
  icc2k: number;
  /** Two-way mixed effects, consistency (ICC(3,1), ICC(3,k)). */
  icc3: number;
  icc3k: number;
  msr: number;
  msc: number;
  mse: number;
  msw: number;
}

/** Intraclass correlations of an n (participants) × k (sessions or raters) matrix, from ANOVA mean squares. */
export function icc(x: number[][]): IccResult {
  const n = x.length;
  const k = x[0].length;
  const grand = mean(x.flat());
  const rowMeans = x.map((r) => mean(r));
  const colMeans = Array.from({ length: k }, (_, j) => mean(x.map((r) => r[j])));
  let ssr = 0;
  let ssc = 0;
  let sst = 0;
  for (let i = 0; i < n; i++) ssr += k * (rowMeans[i] - grand) ** 2;
  for (let j = 0; j < k; j++) ssc += n * (colMeans[j] - grand) ** 2;
  for (let i = 0; i < n; i++) for (let j = 0; j < k; j++) sst += (x[i][j] - grand) ** 2;
  const sse = sst - ssr - ssc;
  const msr = ssr / (n - 1);
  const msc = ssc / (k - 1);
  const mse = sse / ((n - 1) * (k - 1));
  const msw = (ssc + sse) / (n * (k - 1));
  return {
    icc1: (msr - msw) / (msr + (k - 1) * msw),
    icc1k: (msr - msw) / msr,
    icc2: (msr - mse) / (msr + (k - 1) * mse + (k * (msc - mse)) / n),
    icc2k: (msr - mse) / (msr + (msc - mse) / n),
    icc3: (msr - mse) / (msr + (k - 1) * mse),
    icc3k: (msr - mse) / msr,
    msr,
    msc,
    mse,
    msw,
  };
}

/** Expected observed correlation given the true correlation and the reliabilities of the two measures. */
export const attenuate = (rTrue: number, relX: number, relY: number) => rTrue * Math.sqrt(relX * relY);

/** Spearman's correction for attenuation. */
export const disattenuate = (rObs: number, relX: number, relY: number) => rObs / Math.sqrt(relX * relY);

/**
 * Reliability of a difference score A − B from the reliabilities and variances of A and B and their
 * observed correlation (classical test theory, uncorrelated errors).
 */
export function differenceReliability(relA: number, relB: number, varA: number, varB: number, rAB: number): number {
  const cov = rAB * Math.sqrt(varA * varB);
  return (relA * varA + relB * varB - 2 * cov) / (varA + varB - 2 * cov);
}
