/**
 * ERP amplitude and latency measures, as used on the "Measuring ERPs" page.
 *
 * Conventions (checked against MNE-Python / NumPy in __tests__/erpMeasures.test.ts):
 * - A window [t0, t1] includes both edges (like Evoked.crop and Evoked.get_peak).
 * - Areas are trapezoidal integrals (numpy.trapezoid) in µV·s.
 * - Polarity 'pos' measures a positive component, 'neg' a negative one; amplitudes keep their sign.
 */

export type Polarity = 'pos' | 'neg';
type Arr = ArrayLike<number>;

/** Inclusive sample indices of the window [t0, t1]. */
export function windowIdx(times: Arr, t0: number, t1: number): [number, number] {
  const eps = 1e-9;
  let i0 = 0;
  while (i0 < times.length && times[i0] < t0 - eps) i0++;
  let i1 = times.length - 1;
  while (i1 >= 0 && times[i1] > t1 + eps) i1--;
  return [i0, i1];
}

const sgn = (p: Polarity) => (p === 'pos' ? 1 : -1);

export interface PeakResult {
  amplitude: number;
  latency: number;
  index: number;
}

/** Largest (pos) or most negative (neg) sample in the window, as Evoked.get_peak(mode='pos'|'neg'). */
export function peak(x: Arr, times: Arr, t0: number, t1: number, pol: Polarity): PeakResult {
  const [i0, i1] = windowIdx(times, t0, t1);
  const s = sgn(pol);
  let best = i0;
  for (let i = i0; i <= i1; i++) if (s * x[i] > s * x[best]) best = i;
  return { amplitude: x[best], latency: times[best], index: best };
}

/**
 * Local peak: the largest point in the window that is at least as large as its two neighbours and
 * larger than the mean of the k points on each side (neighbours may lie outside the window). Null if none qualifies.
 */
export function localPeak(x: Arr, times: Arr, t0: number, t1: number, pol: Polarity, k = 3): PeakResult | null {
  const [i0, i1] = windowIdx(times, t0, t1);
  const s = sgn(pol);
  let best = -1;
  for (let i = Math.max(i0, k); i <= Math.min(i1, x.length - 1 - k); i++) {
    const v = s * x[i];
    if (!(v >= s * x[i - 1] && v >= s * x[i + 1])) continue;
    let left = 0;
    let right = 0;
    for (let j = 1; j <= k; j++) {
      left += s * x[i - j];
      right += s * x[i + j];
    }
    if (v > left / k && v > right / k && (best < 0 || v > s * x[best])) best = i;
  }
  return best < 0 ? null : { amplitude: x[best], latency: times[best], index: best };
}

/** Mean voltage in the window. */
export function meanAmplitude(x: Arr, times: Arr, t0: number, t1: number): number {
  const [i0, i1] = windowIdx(times, t0, t1);
  let s = 0;
  for (let i = i0; i <= i1; i++) s += x[i];
  return s / (i1 - i0 + 1);
}

export type AreaMode = 'positive' | 'negative' | 'signed' | 'unsigned';

/** Trapezoidal area in the window: of the positive part, the negative part (≤ 0), the signal, or |signal|. */
export function area(x: Arr, times: Arr, t0: number, t1: number, mode: AreaMode): number {
  const [i0, i1] = windowIdx(times, t0, t1);
  const f = (v: number) => (mode === 'positive' ? Math.max(v, 0) : mode === 'negative' ? Math.min(v, 0) : mode === 'unsigned' ? Math.abs(v) : v);
  let a = 0;
  for (let i = i0 + 1; i <= i1; i++) a += ((f(x[i - 1]) + f(x[i])) / 2) * (times[i] - times[i - 1]);
  return a;
}

/**
 * Fractional area latency: the time at which the cumulative area of the component's polarity
 * (positive part for 'pos', negative part for 'neg') reaches `frac` of its total in the window.
 * Cumulative trapezoidal area, interpolated linearly between samples. NaN if the area is zero.
 */
export function fractionalAreaLatency(x: Arr, times: Arr, t0: number, t1: number, frac: number, pol: Polarity): number {
  const [i0, i1] = windowIdx(times, t0, t1);
  const s = sgn(pol);
  const r = (i: number) => Math.max(s * x[i], 0);
  const cum = [0];
  for (let i = i0 + 1; i <= i1; i++) cum.push(cum[cum.length - 1] + ((r(i - 1) + r(i)) / 2) * (times[i] - times[i - 1]));
  const total = cum[cum.length - 1];
  if (!(total > 0)) return NaN;
  const target = frac * total;
  for (let j = 1; j < cum.length; j++)
    if (cum[j] >= target) {
      const span = cum[j] - cum[j - 1];
      const f = span > 0 ? (target - cum[j - 1]) / span : 0;
      return times[i0 + j - 1] + f * (times[i0 + j] - times[i0 + j - 1]);
    }
  return times[i1];
}

/**
 * Fractional peak latency (onset): find the peak in the window, then go back in time to where the
 * signal first falls below `frac` of the peak amplitude; linear interpolation between the two
 * samples around the crossing. NaN if it never falls below within the window.
 */
export function fractionalPeakLatency(x: Arr, times: Arr, t0: number, t1: number, frac: number, pol: Polarity): number {
  const [i0] = windowIdx(times, t0, t1);
  const pk = peak(x, times, t0, t1, pol);
  const s = sgn(pol);
  const target = frac * s * pk.amplitude;
  if (!(target > 0)) return NaN;
  for (let i = pk.index; i > i0; i--) {
    const hi = s * x[i];
    const lo = s * x[i - 1];
    if (lo < target && hi >= target) return times[i - 1] + ((target - lo) / (hi - lo)) * (times[i] - times[i - 1]);
  }
  return NaN;
}

/* ---------- Jackknife (Miller, Patterson & Ulrich 1998; Ulrich & Miller 2001; Smulders 2010) ---------- */

/** Averages of all rows but one: row i of the result leaves out subject i. */
export function leaveOneOut(rows: Arr[]): Float64Array[] {
  const n = rows.length;
  const m = rows[0].length;
  const sum = new Float64Array(m);
  for (const r of rows) for (let j = 0; j < m; j++) sum[j] += r[j];
  return rows.map((r) => Float64Array.from({ length: m }, (_, j) => (sum[j] - r[j]) / (n - 1)));
}

/**
 * Jackknife test of a mean difference from leave-one-out scores J_i (e.g. latency difference
 * measured on each leave-one-out grand average): t = mean(J) / SE_J with
 * SE_J = sqrt((n−1)/n · Σ(J_i − mean J)²), which equals the ordinary one-sample t of the J_i divided
 * by (n − 1) (Ulrich & Miller, 2001). df = n − 1.
 */
export function jackknifeT(J: number[]): { mean: number; se: number; t: number; tUncorrected: number; df: number } {
  const n = J.length;
  const mean = J.reduce((a, b) => a + b, 0) / n;
  const ss = J.reduce((a, b) => a + (b - mean) ** 2, 0);
  const se = Math.sqrt(((n - 1) / n) * ss);
  const tUncorrected = mean / Math.sqrt(ss / (n - 1) / n);
  return { mean, se, t: mean / se, tUncorrected, df: n - 1 };
}

/** Smulders (2010): single-subject estimates retrieved from leave-one-out scores, s_i = n·mean(J) − (n−1)·J_i. */
export function retrieveSubjectScores(J: number[]): number[] {
  const n = J.length;
  const mean = J.reduce((a, b) => a + b, 0) / n;
  return J.map((j) => n * mean - (n - 1) * j);
}

/* ---------- Simulation helpers shared by the demos ---------- */

/** AR(1) noise with unit variance: x_t = a·x_{t−1} + sqrt(1−a²)·e_t (temporally correlated, low-pass). */
export function ar1Noise(n: number, a: number, randn: () => number): Float64Array {
  const out = new Float64Array(n);
  const g = Math.sqrt(1 - a * a);
  let v = randn();
  for (let i = 0; i < n; i++) {
    v = a * v + g * randn();
    out[i] = v;
  }
  return out;
}

/** Subtract the mean of the samples with t0 ≤ t ≤ t1 (baseline correction), in place. */
export function baselineCorrect(x: Float64Array, times: Arr, t0: number, t1: number): Float64Array {
  const b = meanAmplitude(x, times, t0, t1);
  for (let i = 0; i < x.length; i++) x[i] -= b;
  return x;
}

/** Gaussian bump: amplitude · exp(−(t − mu)² / (2 sd²)). */
export function gaussBump(times: Arr, amplitude: number, mu: number, sd: number): Float64Array {
  return Float64Array.from({ length: times.length }, (_, i) => amplitude * Math.exp(-((times[i] - mu) ** 2) / (2 * sd * sd)));
}
