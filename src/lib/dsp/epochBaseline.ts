/**
 * Epoching and baseline-correction helpers for the preprocessing/epoching-baseline and
 * preprocessing/pipeline-order demos. Conventions follow MNE-Python (mne.baseline.rescale,
 * mne.Epochs); tested against MNE 1.13 in __tests__/epochBaseline.test.ts.
 */

/**
 * Indices [i0, i1) of the samples MNE averages for a baseline (bmin, bmax) in seconds:
 * the first sample at or after bmin to the last sample at or before bmax, inclusive.
 * null bmin/bmax mean the start/end of the epoch, as in MNE.
 */
export function baselineIndices(times: ArrayLike<number>, bmin: number | null, bmax: number | null): [number, number] {
  const n = times.length;
  let i0 = 0;
  if (bmin !== null) {
    i0 = n;
    for (let i = 0; i < n; i++)
      if (times[i] >= bmin - 1e-9) {
        i0 = i;
        break;
      }
  }
  let i1 = n;
  if (bmax !== null) {
    i1 = 0;
    for (let i = n - 1; i >= 0; i--)
      if (times[i] <= bmax + 1e-9) {
        i1 = i + 1;
        break;
      }
  }
  if (i1 <= i0) throw new Error('empty baseline interval');
  return [i0, i1];
}

/** Mean of x over the baseline interval (MNE convention). */
export function baselineMean(x: ArrayLike<number>, times: ArrayLike<number>, bmin: number | null, bmax: number | null): number {
  const [i0, i1] = baselineIndices(times, bmin, bmax);
  let s = 0;
  for (let i = i0; i < i1; i++) s += x[i];
  return s / (i1 - i0);
}

/** mne.baseline.rescale(x, times, (bmin, bmax), mode='mean'): subtract the baseline mean. */
export function baselineCorrect(x: ArrayLike<number>, times: ArrayLike<number>, bmin: number | null, bmax: number | null): Float64Array {
  const m = baselineMean(x, times, bmin, bmax);
  return Float64Array.from(x, (v) => v - m);
}

/** Mean of x over [t0, t1] seconds (same inclusive sample convention as the baseline). */
export function windowMean(x: ArrayLike<number>, times: ArrayLike<number>, t0: number, t1: number): number {
  return baselineMean(x, times, t0, t1);
}

/**
 * Cut epochs from continuous data: for each event sample, the samples from round(tmin*sfreq)
 * to round(tmax*sfreq) around it (MNE includes both ends). Events whose epoch would leave the
 * data are skipped; `kept` lists the indices of the events used.
 */
export function cutEpochs(
  x: ArrayLike<number>,
  sfreq: number,
  events: number[],
  tmin: number,
  tmax: number,
): { epochs: Float64Array[]; times: Float64Array; kept: number[] } {
  const s0 = Math.round(tmin * sfreq);
  const s1 = Math.round(tmax * sfreq);
  const nt = s1 - s0 + 1;
  const times = Float64Array.from({ length: nt }, (_, i) => (s0 + i) / sfreq);
  const epochs: Float64Array[] = [];
  const kept: number[] = [];
  events.forEach((ev, k) => {
    const a = ev + s0;
    if (a < 0 || a + nt > x.length) return;
    const e = new Float64Array(nt);
    for (let i = 0; i < nt; i++) e[i] = x[a + i];
    epochs.push(e);
    kept.push(k);
  });
  return { epochs, times, kept };
}

/** Sample-by-sample average of equal-length arrays. */
export function averageOf(xs: ArrayLike<number>[]): Float64Array {
  const n = xs[0]?.length ?? 0;
  const out = new Float64Array(n);
  for (const x of xs) for (let i = 0; i < n; i++) out[i] += x[i] / xs.length;
  return out;
}

/**
 * Regression-based baseline (Alday, 2019) for one measure: regress the post-stimulus scores on
 * condition (0/1) and the pre-stimulus baseline means, y = b0 + b1·cond + b2·base. Returns the
 * condition effect b1 and the baseline slope b2 (b2 = 1 is ordinary baseline subtraction,
 * b2 = 0 is no correction). Ordinary least squares.
 */
export function regressionBaseline(y: number[], cond: number[], base: number[]): { effect: number; slope: number; intercept: number } {
  const n = y.length;
  // Normal equations for 3 predictors.
  const X = y.map((_, i) => [1, cond[i], base[i]]);
  const A = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  const b = [0, 0, 0];
  for (let i = 0; i < n; i++)
    for (let r = 0; r < 3; r++) {
      b[r] += X[i][r] * y[i];
      for (let c = 0; c < 3; c++) A[r][c] += X[i][r] * X[i][c];
    }
  const sol = solve3(A, b);
  return { intercept: sol[0], effect: sol[1], slope: sol[2] };
}

function solve3(A: number[][], b: number[]): number[] {
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < 3; c++) {
    let p = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < 3; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k < 4; k++) M[r][k] -= f * M[c][k];
    }
  }
  return [M[0][3] / M[0][0], M[1][3] / M[1][1], M[2][3] / M[2][2]];
}

/**
 * Overlap from adjacent trials (Woldorff, 1993): the distortion added to an average is the ERP
 * convolved with the distribution of the onsets of the previous (and next) stimuli relative to
 * the time-locking event. `erp(t)` is the response to one stimulus (t in s, 0 outside its
 * support); SOAs are drawn uniformly from [soaMin, soaMax]. Returns the expected overlap at the
 * given times from the previous `nPrev` and next `nNext` stimuli.
 */
export function expectedOverlap(
  erp: (t: number) => number,
  times: ArrayLike<number>,
  soaMin: number,
  soaMax: number,
  nPrev = 2,
  nNext = 2,
  nGrid = 200,
): Float64Array {
  const out = new Float64Array(times.length);
  // Distribution of the k-th previous onset: sum of k uniform SOAs. Approximate by a grid.
  const grid = (k: number): { v: number; w: number }[] => {
    let dist: Map<number, number> = new Map([[0, 1]]);
    const step = soaMax > soaMin ? (soaMax - soaMin) / nGrid : 0;
    const vals = step > 0 ? Array.from({ length: nGrid + 1 }, (_, i) => soaMin + i * step) : [soaMin];
    const wEach = 1 / vals.length;
    for (let j = 0; j < k; j++) {
      const next = new Map<number, number>();
      for (const [v, w] of dist)
        for (const s of vals) {
          const key = Math.round((v + s) * 1e4) / 1e4;
          next.set(key, (next.get(key) ?? 0) + w * wEach);
        }
      dist = next;
    }
    return Array.from(dist, ([v, w]) => ({ v, w }));
  };
  for (let k = 1; k <= Math.max(nPrev, nNext); k++) {
    const d = grid(k);
    for (let i = 0; i < times.length; i++) {
      let s = 0;
      for (const { v, w } of d) {
        if (k <= nPrev) s += w * erp(times[i] + v);
        if (k <= nNext) s += w * erp(times[i] - v);
      }
      out[i] += s;
    }
  }
  return out;
}
