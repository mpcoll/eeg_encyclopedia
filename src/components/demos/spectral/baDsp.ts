/**
 * Helpers for the bands-alpha page: Savitzky–Golay smoothing (as scipy.signal.savgol_filter with
 * its default mode="interp"), a straight-line fit of the aperiodic background in log-log
 * coordinates, and two estimators of the individual alpha frequency (peak and centre of gravity).
 */

/** Solve a small dense linear system A x = b (Gaussian elimination with partial pivoting). */
function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

/** Least-squares polynomial fit of y(t) of the given order; returns the coefficients (ascending). */
function polyfit(t: number[], y: number[], order: number): number[] {
  const m = order + 1;
  const A = Array.from({ length: m }, () => new Array<number>(m).fill(0));
  const b = new Array<number>(m).fill(0);
  for (let i = 0; i < t.length; i++) {
    const pw = [1];
    for (let k = 1; k < 2 * m; k++) pw.push(pw[k - 1] * t[i]);
    for (let r = 0; r < m; r++) {
      b[r] += pw[r] * y[i];
      for (let c = 0; c < m; c++) A[r][c] += pw[r + c];
    }
  }
  return solve(A, b);
}

const polyval = (c: number[], t: number) => c.reduceRight((acc, v) => acc * t + v, 0);

/**
 * Savitzky–Golay smoothing with an odd frame length (in bins) and polynomial order. Interior points
 * use the centred frame; the first and last half-frames are taken from a polynomial fitted to the
 * first and last frame, as scipy.signal.savgol_filter does with mode="interp".
 */
export function savgol(y: ArrayLike<number>, frame: number, order: number): Float64Array {
  const n = y.length;
  const out = new Float64Array(n);
  if (n < frame) return Float64Array.from(y);
  const h = (frame - 1) / 2;
  const t = Array.from({ length: frame }, (_, j) => (j - h) / h); // scaled to [-1, 1]
  // Interior: the smoothed centre value is a fixed linear combination of the frame (the SG kernel).
  const kernel = new Array<number>(frame).fill(0);
  for (let j = 0; j < frame; j++) {
    const e = new Array<number>(frame).fill(0);
    e[j] = 1;
    kernel[j] = polyval(polyfit(t, e, order), 0);
  }
  for (let i = h; i < n - h; i++) {
    let s = 0;
    for (let j = 0; j < frame; j++) s += kernel[j] * y[i - h + j];
    out[i] = s;
  }
  const edge = (start: number, idx: number[]) => {
    const c = polyfit(t, Array.from({ length: frame }, (_, j) => y[start + j]), order);
    for (const i of idx) out[i] = polyval(c, (i - start - h) / h);
  };
  edge(0, Array.from({ length: h }, (_, i) => i));
  edge(n - frame, Array.from({ length: h }, (_, i) => n - h + i));
  return out;
}

/** Straight line fitted to log10(power) against log10(frequency), outside an excluded range. */
export function fitAperiodic(freqs: ArrayLike<number>, psd: ArrayLike<number>, fit: [number, number], exclude: [number, number]): { offset: number; slope: number; line: Float64Array } {
  const t: number[] = [];
  const y: number[] = [];
  for (let i = 0; i < freqs.length; i++) {
    const f = freqs[i];
    if (f >= fit[0] && f <= fit[1] && (f < exclude[0] || f > exclude[1]) && psd[i] > 0) {
      t.push(Math.log10(f));
      y.push(Math.log10(psd[i]));
    }
  }
  const [offset, slope] = polyfit(t, y, 1);
  const line = Float64Array.from(freqs, (f) => (f > 0 ? 10 ** (offset + slope * Math.log10(f)) : NaN));
  return { offset, slope, line };
}

export interface IafEstimate {
  /** Frequency of the largest value in the search range (Hz). */
  paf: number;
  /** False when that largest value sits on the edge of the range: no peak inside it. */
  hasPeak: boolean;
  /** Centre of gravity: power-weighted mean frequency in the search range (Hz). */
  cog: number;
}

/**
 * PAF and CoG in a search range. The PAF counts as a peak only if it lies inside the range (not on its
 * first or last bin) and is higher than its neighbours on both sides. Negative values (possible
 * after subtracting an aperiodic fit) are treated as zero for the CoG.
 */
export function estimateIaf(freqs: ArrayLike<number>, psd: ArrayLike<number>, range: [number, number]): IafEstimate {
  let best = -1;
  let first = -1;
  let last = -1;
  let num = 0;
  let den = 0;
  for (let i = 0; i < freqs.length; i++) {
    const f = freqs[i];
    if (f < range[0] || f > range[1]) continue;
    if (first < 0) first = i;
    last = i;
    if (best < 0 || psd[i] > psd[best]) best = i;
    const p = Math.max(0, psd[i]);
    num += f * p;
    den += p;
  }
  const hasPeak = best > first && best < last && psd[best] > psd[best - 1] && psd[best] > psd[best + 1];
  return { paf: best >= 0 ? freqs[best] : NaN, hasPeak, cog: den > 0 ? num / den : NaN };
}

export const median = (v: number[]) => {
  if (!v.length) return NaN;
  const s = [...v].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

/** Linear interpolation of y(x) (x increasing) at xi; NaN outside the range. */
export function interp(x: ArrayLike<number>, y: ArrayLike<number>, xi: number): number {
  if (xi < x[0] || xi > x[x.length - 1]) return NaN;
  let lo = 0;
  let hi = x.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (x[mid] <= xi) lo = mid;
    else hi = mid;
  }
  const w = x[hi] === x[lo] ? 0 : (xi - x[lo]) / (x[hi] - x[lo]);
  return y[lo] * (1 - w) + y[hi] * w;
}

/** Klimesch-style bands anchored to the IAF (offsets in Hz), as in Klimesch (1999). */
export const IAF_BANDS = {
  theta: [-6, -4] as [number, number],
  lowerAlpha: [-4, 0] as [number, number],
  upperAlpha: [0, 2] as [number, number],
};
