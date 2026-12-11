/**
 * Confidence bands for group ERP plots: between-participant t intervals, within-participant
 * intervals (Cousineau, 2005, with Morey's 2008 correction) and the interval of a difference wave.
 */
import { tCrit } from '../../../lib/dsp/stats';

export interface Band {
  mean: Float64Array;
  lo: Float64Array;
  hi: Float64Array;
  /** Half-width of the interval at each time. */
  half: Float64Array;
}

/** 95% t interval across participants at each time (rows = participants). */
export function betweenCI(rows: ArrayLike<number>[]): Band {
  const n = rows.length;
  const nT = rows[0].length;
  const k = tCrit(n - 1);
  const mean = new Float64Array(nT);
  const half = new Float64Array(nT);
  for (let t = 0; t < nT; t++) {
    let m = 0;
    for (const r of rows) m += r[t];
    m /= n;
    let s = 0;
    for (const r of rows) s += (r[t] - m) ** 2;
    mean[t] = m;
    half[t] = (k * Math.sqrt(s / (n - 1))) / Math.sqrt(n);
  }
  return { mean, half, lo: mean.map((m, t) => m - half[t]), hi: mean.map((m, t) => m + half[t]) };
}

/**
 * Within-participant 95% intervals for J conditions measured in the same participants
 * (conds[j][s] = waveform of participant s in condition j): each participant's mean over
 * conditions is replaced by the grand mean, then the t interval is widened by √(J / (J − 1)).
 */
export function withinCI(conds: ArrayLike<number>[][]): Band[] {
  const J = conds.length;
  const n = conds[0].length;
  const nT = conds[0][0].length;
  const subjMean = Array.from({ length: n }, (_, s) => {
    const m = new Float64Array(nT);
    for (let j = 0; j < J; j++) for (let t = 0; t < nT; t++) m[t] += conds[j][s][t] / J;
    return m;
  });
  const grand = new Float64Array(nT);
  for (const m of subjMean) for (let t = 0; t < nT; t++) grand[t] += m[t] / n;
  const corr = Math.sqrt(J / (J - 1));
  return conds.map((rows) => {
    const norm = rows.map((r, s) => Float64Array.from({ length: nT }, (_, t) => r[t] - subjMean[s][t] + grand[t]));
    const b = betweenCI(norm);
    const half = b.half.map((h) => h * corr);
    // The mean of the normalized data equals the condition mean.
    return { mean: b.mean, half, lo: b.mean.map((m, t) => m - half[t]), hi: b.mean.map((m, t) => m + half[t]) };
  });
}

/** Participant-wise difference a − b. */
export function differences(a: ArrayLike<number>[], b: ArrayLike<number>[]): Float64Array[] {
  return a.map((r, s) => Float64Array.from(r, (v, t) => v - b[s][t]));
}

/** Time points where the interval of the difference excludes zero. */
export function excludesZero(band: Band): boolean[] {
  return Array.from(band.lo, (lo, t) => lo > 0 || band.hi[t] < 0);
}
