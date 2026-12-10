/**
 * Simulation helpers for the analysis/erp-averaging demos: an ERP made of Gaussian components,
 * added to independent 1/f background noise on every trial, and the quantities computed from the
 * average (residual noise, the ± average, latency-jittered components).
 */
import { colouredNoise } from '../../../lib/dsp/simulate';
import { gaussian, rng } from '../../../lib/dsp/random';

export interface ErpComponent {
  /** Peak latency (s). */
  latency: number;
  /** Peak amplitude (µV, signed). */
  amplitude: number;
  /** Standard deviation of the Gaussian shape (s). */
  sd: number;
}

/** A P1–N1–P3-like waveform at a parietal site. */
export const AVG_COMPONENTS: ErpComponent[] = [
  { latency: 0.1, amplitude: 2, sd: 0.015 },
  { latency: 0.17, amplitude: -4, sd: 0.02 },
  { latency: 0.35, amplitude: 8, sd: 0.07 },
];

export function times(sfreq: number, tmin: number, tmax: number): number[] {
  const n = Math.round((tmax - tmin) * sfreq) + 1;
  return Array.from({ length: n }, (_, i) => tmin + i / sfreq);
}

/** The noise-free waveform, with every component shifted by `shift` seconds. */
export function erpWaveform(t: ArrayLike<number>, comps: ErpComponent[], shift = 0, gain = 1): Float64Array {
  const out = new Float64Array(t.length);
  for (const c of comps)
    for (let i = 0; i < t.length; i++) {
      const d = t[i] - c.latency - shift;
      out[i] += gain * c.amplitude * Math.exp(-(d * d) / (2 * c.sd * c.sd));
    }
  return out;
}

/** Independent 1/f^beta noise trials, each scaled to the given RMS (µV). */
export function noiseTrials(nTrials: number, n: number, rmsUv: number, seed: number, beta = 1): Float64Array[] {
  const randn = gaussian(rng(seed));
  return Array.from({ length: nTrials }, () => {
    const x = colouredNoise(n, beta, randn);
    for (let i = 0; i < n; i++) x[i] *= rmsUv;
    return x;
  });
}

export function mean(trials: ArrayLike<number>[], count = trials.length): Float64Array {
  const n = trials[0].length;
  const out = new Float64Array(n);
  for (let k = 0; k < count; k++) for (let i = 0; i < n; i++) out[i] += trials[k][i];
  for (let i = 0; i < n; i++) out[i] /= count;
  return out;
}

/**
 * The ± average (Schimmel, 1967): every other trial is inverted before averaging, which cancels
 * the time-locked signal and keeps noise of the same size as in the ordinary average. An odd
 * last trial is left out, so the count is even.
 */
export function plusMinus(trials: ArrayLike<number>[], count = trials.length): Float64Array {
  const m = count - (count % 2);
  const n = trials[0].length;
  const out = new Float64Array(n);
  if (m === 0) return out.fill(NaN);
  for (let k = 0; k < m; k++) {
    const s = k % 2 === 0 ? 1 : -1;
    for (let i = 0; i < n; i++) out[i] += s * trials[k][i];
  }
  for (let i = 0; i < n; i++) out[i] /= m;
  return out;
}

export function rms(x: ArrayLike<number>, from = 0, to = x.length): number {
  let s = 0;
  for (let i = from; i < to; i++) s += x[i] * x[i];
  return Math.sqrt(s / Math.max(1, to - from));
}

export function rmsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s / a.length);
}

/** Index of the maximum (or minimum, with sign −1) of x within [from, to). */
export function argExtreme(x: ArrayLike<number>, from: number, to: number, sign = 1): number {
  let best = from;
  for (let i = from; i < to; i++) if (sign * x[i] > sign * x[best]) best = i;
  return best;
}

/** Full width at half maximum of a single positive peak at index p (linear interpolation). */
export function fwhm(x: ArrayLike<number>, p: number, dt: number): number {
  const half = x[p] / 2;
  let l = p;
  while (l > 0 && x[l] > half) l--;
  let r = p;
  while (r < x.length - 1 && x[r] > half) r++;
  const li = l + (half - x[l]) / (x[l + 1] - x[l] || 1);
  const ri = r - 1 + (x[r - 1] - half) / (x[r - 1] - x[r] || 1);
  return (ri - li) * dt;
}

/**
 * Woody (1967) alignment: each trial is shifted by the lag (within ±maxLag samples) that maximizes
 * its cross-covariance with a template inside [from, to); the template is then replaced by the new
 * average and the procedure repeated. Returns the aligned average and the lags (samples).
 */
export function woody(trials: ArrayLike<number>[], template: ArrayLike<number>, from: number, to: number, maxLag: number, iterations = 3): { avg: Float64Array; lags: number[] } {
  const n = trials[0].length;
  let tpl: Float64Array = Float64Array.from(template);
  let lags = trials.map(() => 0);
  let avg: Float64Array = mean(trials);
  for (let it = 0; it < iterations; it++) {
    lags = trials.map((x) => {
      let best = 0;
      let bestVal = -Infinity;
      for (let lag = -maxLag; lag <= maxLag; lag++) {
        let s = 0;
        for (let i = from; i < to; i++) {
          const j = i + lag;
          if (j >= 0 && j < n) s += x[j] * tpl[i];
        }
        if (s > bestVal) {
          bestVal = s;
          best = lag;
        }
      }
      return best;
    });
    avg = new Float64Array(n);
    const cnt = new Float64Array(n);
    trials.forEach((x, k) => {
      for (let i = 0; i < n; i++) {
        const j = i + lags[k];
        if (j >= 0 && j < n) {
          avg[i] += x[j];
          cnt[i] += 1;
        }
      }
    });
    for (let i = 0; i < n; i++) avg[i] = cnt[i] ? avg[i] / cnt[i] : NaN;
    tpl = avg;
  }
  return { avg, lags };
}
