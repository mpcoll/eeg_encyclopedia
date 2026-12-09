/**
 * Spectral parameterization ("specparam", formerly FOOOF; Donoghue et al., 2020), following the
 * algorithm of the specparam 2.0 Python package step by step:
 *   1. robust aperiodic fit: fit all points, keep those below the fit, refit;
 *   2. flatten the spectrum (log power minus the aperiodic fit);
 *   3. find peaks one at a time: tallest point of the flattened spectrum, stop when it is below
 *      peak_threshold × SD of what remains or below min_peak_height; width from the half-height
 *      point on the shorter side; subtract a Gaussian with that guess and repeat;
 *   4. drop guesses too close to the edges or overlapping a taller neighbour;
 *   5. fit all Gaussians jointly to the flattened spectrum;
 *   6. refit the aperiodic component to the spectrum with the peaks removed.
 * Differences from the package: the nonlinear fits use a Levenberg–Marquardt solver with box
 * constraints (the package uses SciPy's trust-region-reflective curve_fit), so parameters can
 * differ in the last digits. Power is log10 power, frequencies are linear (as in the package).
 */

export type AperiodicMode = 'fixed' | 'knee';

export interface SpecparamSettings {
  /** Peak bandwidth limits in Hz (as the package's peak_width_limits, i.e. 2 × Gaussian SD). */
  peakWidthLimits?: [number, number];
  maxNPeaks?: number;
  /** Absolute threshold on peak height above the aperiodic fit (log10 power). */
  minPeakHeight?: number;
  /** Relative threshold, in SDs of the flattened spectrum. */
  peakThreshold?: number;
  aperiodicMode?: AperiodicMode;
}

export interface Peak {
  /** Centre frequency (Hz). */
  cf: number;
  /** Height above the aperiodic fit at the centre frequency (log10 power). */
  pw: number;
  /** Bandwidth (Hz): 2 × the Gaussian's SD, as the package reports it. */
  bw: number;
}

export interface SpecparamResult {
  freqs: number[];
  /** Input spectrum, log10 power. */
  power: number[];
  /** offset, exponent (fixed) or offset, knee, exponent (knee). */
  aperiodic: { offset: number; knee: number; exponent: number };
  peaks: Peak[];
  apFit: number[];
  model: number[];
  /** Peak-free spectrum flattened: power − aperiodic fit. */
  flat: number[];
  rSquared: number;
  /** Mean absolute error of the model (log10 power). */
  error: number;
}

/* ---------- model functions ---------- */

export function aperiodicCurve(freqs: ArrayLike<number>, offset: number, knee: number, exponent: number, mode: AperiodicMode): number[] {
  return Array.from(freqs, (f) => (mode === 'knee' ? offset - Math.log10(knee + f ** exponent) : offset - exponent * Math.log10(f)));
}

/** Sum of Gaussians; params = [cf, height, sd, cf, height, sd, ...]. */
export function gaussians(freqs: ArrayLike<number>, params: number[]): number[] {
  const out = new Array<number>(freqs.length).fill(0);
  for (let p = 0; p + 2 < params.length; p += 3)
    for (let i = 0; i < freqs.length; i++) out[i] += params[p + 1] * Math.exp(-((freqs[i] - params[p]) ** 2) / (2 * params[p + 2] ** 2));
  return out;
}

/* ---------- bounded Levenberg–Marquardt ---------- */

function solve(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    if (Math.abs(M[piv][c]) < 1e-300) return null;
    [M[c], M[piv]] = [M[piv], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const k = M[r][c] / M[c][c];
      for (let j = c; j <= n; j++) M[r][j] -= k * M[c][j];
    }
  }
  return M.map((r, i) => r[n] / r[i]);
}

/** Minimize Σ (model(p) − y)² with lo ≤ p ≤ hi (finite-difference Jacobian). */
export function fitLM(model: (p: number[]) => number[], y: number[], p0: number[], lo: number[], hi: number[], maxIter = 200): number[] {
  const clamp = (p: number[]) => p.map((v, i) => Math.min(hi[i], Math.max(lo[i], v)));
  let p = clamp(p0);
  const sse = (q: number[]) => model(q).reduce((s, v, i) => s + (v - y[i]) ** 2, 0);
  let cost = sse(p);
  let lambda = 1e-3;
  for (let it = 0; it < maxIter; it++) {
    const f0 = model(p);
    const r = f0.map((v, i) => y[i] - v);
    const J = p.map((v, j) => {
      const h = 1e-6 * Math.max(1, Math.abs(v));
      const q = p.slice();
      q[j] = v + h;
      const f1 = model(q);
      return f1.map((u, i) => (u - f0[i]) / h);
    }); // J[j][i]
    const n = p.length;
    const JTJ = Array.from({ length: n }, (_, a) => Array.from({ length: n }, (_, b) => J[a].reduce((s, v, i) => s + v * J[b][i], 0)));
    const JTr = J.map((col) => col.reduce((s, v, i) => s + v * r[i], 0));
    let improved = false;
    for (let tries = 0; tries < 20; tries++) {
      const A = JTJ.map((row, a) => row.map((v, b) => (a === b ? v * (1 + lambda) + 1e-12 : v)));
      const step = solve(A, JTr);
      if (!step) break;
      const q = clamp(p.map((v, i) => v + step[i]));
      const c = sse(q);
      if (c < cost) {
        const rel = (cost - c) / Math.max(cost, 1e-300);
        p = q;
        cost = c;
        lambda = Math.max(lambda / 10, 1e-12);
        improved = true;
        if (rel < 1e-10) return p;
        break;
      }
      lambda *= 10;
    }
    if (!improved) break;
  }
  return p;
}

/* ---------- algorithm steps ---------- */

/** numpy.percentile with linear interpolation (q in percent). */
function percentile(values: number[], q: number): number {
  const s = values.slice().sort((a, b) => a - b);
  const pos = (q / 100) * (s.length - 1);
  const i = Math.floor(pos);
  return i + 1 < s.length ? s[i] + (pos - i) * (s[i + 1] - s[i]) : s[i];
}

function apFit(freqs: number[], power: number[], mode: AperiodicMode, p0?: number[]): number[] {
  if (mode === 'fixed') {
    // offset − χ·log10(f) is linear in (offset, χ): ordinary least squares, as curve_fit converges to.
    const x = freqs.map(Math.log10);
    const n = x.length;
    const mx = x.reduce((a, b) => a + b, 0) / n;
    const my = power.reduce((a, b) => a + b, 0) / n;
    let sxy = 0;
    let sxx = 0;
    for (let i = 0; i < n; i++) (sxy += (x[i] - mx) * (power[i] - my)), (sxx += (x[i] - mx) ** 2);
    const slope = sxy / sxx;
    return [my - slope * mx, 0, -slope];
  }
  const guess = p0 ?? [power[0], 0, Math.abs((power[power.length - 1] - power[0]) / (Math.log10(freqs[freqs.length - 1]) - Math.log10(freqs[0])))];
  return fitLM((p) => aperiodicCurve(freqs, p[0], p[1], p[2], 'knee'), power, guess, [-Infinity, -Infinity, -Infinity], [Infinity, Infinity, Infinity]);
}

function robustApFit(freqs: number[], power: number[], mode: AperiodicMode): number[] {
  const p = apFit(freqs, power, mode);
  const init = aperiodicCurve(freqs, p[0], p[1], p[2], mode);
  const flat = power.map((v, i) => Math.max(0, v - init[i]));
  const thresh = percentile(flat, 0.025);
  const keep = flat.map((v, i) => (v <= thresh ? i : -1)).filter((i) => i >= 0);
  return apFit(keep.map((i) => freqs[i]), keep.map((i) => power[i]), mode, p);
}

function estimateFwhm(flat: number[], peak: number, res: number): number {
  const half = 0.5 * flat[peak];
  let le: number | null = null;
  for (let i = peak - 1; i > 0; i--) if (flat[i] <= half) { le = i; break; }
  let ri: number | null = null;
  for (let i = peak + 1; i < flat.length; i++) if (flat[i] <= half) { ri = i; break; }
  const sides = [le, ri].filter((v): v is number => v !== null).map((v) => Math.abs(v - peak));
  return sides.length ? Math.min(...sides) * 2 * res : NaN;
}

const std = (a: number[]) => {
  const m = a.reduce((s, v) => s + v, 0) / a.length;
  return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length);
};

export function specparam(freqs: number[], power: number[], settings: SpecparamSettings = {}): SpecparamResult {
  const widths = settings.peakWidthLimits ?? [0.5, 12];
  const maxN = settings.maxNPeaks ?? Infinity;
  const minH = settings.minPeakHeight ?? 0;
  const thr = settings.peakThreshold ?? 2;
  const mode = settings.aperiodicMode ?? 'fixed';
  const res = freqs[1] - freqs[0];
  const range: [number, number] = [freqs[0], freqs[freqs.length - 1]];

  // 1–2. robust aperiodic fit and flattened spectrum
  const ap0 = robustApFit(freqs, power, mode);
  const ap0Curve = aperiodicCurve(freqs, ap0[0], ap0[1], ap0[2], mode);
  const flat0 = power.map((v, i) => v - ap0Curve[i]);

  // 3. iterative peak search
  let flatIter = flat0.slice();
  let guess: number[][] = [];
  while (guess.length < maxN) {
    let mi = 0;
    for (let i = 1; i < flatIter.length; i++) if (flatIter[i] > flatIter[mi]) mi = i;
    const h = flatIter[mi];
    if (h <= thr * std(flatIter)) break;
    if (!(h > minH)) break;
    const fwhm = estimateFwhm(flatIter, mi, res);
    let sd = Number.isNaN(fwhm) ? (widths[0] + widths[1]) / 2 : fwhm / (2 * Math.sqrt(2 * Math.log(2)));
    if (sd < widths[0] / 2) sd = widths[0] / 2;
    if (sd > widths[1] / 2) sd = widths[0] / 2; // as in the package
    const g = [freqs[mi], h, sd];
    guess.push(g);
    const pk = gaussians(freqs, g);
    flatIter = flatIter.map((v, i) => v - pk[i]);
  }

  // 4. drop peaks near the edges, then overlapping peaks (keep the taller)
  guess = guess.filter(([cf, , sd]) => Math.abs(cf - range[0]) > sd && Math.abs(cf - range[1]) > sd);
  guess.sort((a, b) => a[0] - b[0]);
  const drop = new Set<number>();
  for (let i = 0; i + 1 < guess.length; i++) {
    const b0 = guess[i][0] + guess[i][2] * 0.75;
    const b1 = guess[i + 1][0] - guess[i + 1][2] * 0.75;
    if (b0 > b1) drop.add(guess[i][1] < guess[i + 1][1] ? i : i + 1);
  }
  guess = guess.filter((_, i) => !drop.has(i));

  // 5. joint Gaussian fit to the flattened spectrum
  let pe: number[] = [];
  if (guess.length) {
    const lo: number[] = [];
    const hi: number[] = [];
    for (const [cf, , sd] of guess) {
      lo.push(Math.max(range[0], cf - 2 * 1.5 * sd), 0, widths[0] / 2);
      hi.push(Math.min(range[1], cf + 2 * 1.5 * sd), Infinity, widths[1] / 2);
    }
    pe = fitLM((p) => gaussians(freqs, p), flat0, guess.flat(), lo, hi);
  }
  const peakFit = gaussians(freqs, pe);

  // 6. final aperiodic fit on the peak-removed spectrum
  const ap = apFit(freqs, power.map((v, i) => v - peakFit[i]), mode, ap0);
  const apCurve = aperiodicCurve(freqs, ap[0], ap[1], ap[2], mode);
  const model = apCurve.map((v, i) => v + peakFit[i]);

  const peaks: Peak[] = [];
  for (let p = 0; p + 2 < pe.length; p += 3) {
    let ci = 0;
    for (let i = 1; i < freqs.length; i++) if (Math.abs(freqs[i] - pe[p]) < Math.abs(freqs[ci] - pe[p])) ci = i;
    peaks.push({ cf: pe[p], pw: model[ci] - apCurve[ci], bw: 2 * pe[p + 2] });
  }
  peaks.sort((a, b) => a.cf - b.cf);

  const mp = power.reduce((s, v) => s + v, 0) / power.length;
  const mm = model.reduce((s, v) => s + v, 0) / model.length;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  power.forEach((v, i) => ((sxy += (v - mp) * (model[i] - mm)), (sxx += (v - mp) ** 2), (syy += (model[i] - mm) ** 2)));

  return {
    freqs,
    power,
    aperiodic: { offset: ap[0], knee: mode === 'knee' ? ap[1] : 0, exponent: ap[2] },
    peaks,
    apFit: apCurve,
    model,
    flat: power.map((v, i) => v - apCurve[i]),
    rSquared: (sxy * sxy) / (sxx * syy),
    error: power.reduce((s, v, i) => s + Math.abs(v - model[i]), 0) / power.length,
  };
}
