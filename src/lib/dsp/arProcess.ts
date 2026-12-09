/**
 * Simulated signals with an analytically known power spectrum, for comparing spectral estimators,
 * plus two estimator extras used on the compare-spectral page: Thomson's adaptive multitaper weights
 * (as mne.time_frequency.psd_array_multitaper(adaptive=True)) and the equivalent noise bandwidth.
 *
 * The signal is a sum of independent autoregressive (AR) processes, optionally passed through an
 * IIR filter, plus white noise. Its one-sided PSD (unit²/Hz) is
 *   S(f) = (2 / fs) · [ |H(f)|² · Σ_c σ_c² / |A_c(f)|²  +  σ_w² ],
 * with A_c(f) = 1 − Σ_k a_ck e^{−i2πfk/fs} and H the filter's frequency response.
 */
import { dpssFast as dpss } from './dpssFast';
import { dft } from './spectrum';

export interface ARComponent {
  /** Coefficients a_1 … a_p of x_t = Σ a_k x_{t−k} + σ e_t. */
  a: number[];
  sigma: number;
}

export interface IIRFilter {
  b: number[];
  a: number[]; // a[0] = 1
}

export interface ARSpec {
  sfreq: number;
  components: ARComponent[];
  filter?: IIRFilter;
  /** White noise added after the filter (e.g. amplifier noise). */
  whiteSigma: number;
}

/** AR(2) resonance at f0 Hz with pole radius r (closer to 1 = narrower peak). */
export function ar2(f0: number, r: number, sfreq: number): number[] {
  const w = (2 * Math.PI * f0) / sfreq;
  return [2 * r * Math.cos(w), -r * r];
}

function polyResponse2(coefs: number[], w: number, offset: number, sign: number): number {
  // |c0 + sign·Σ coefs_k e^{−iw(k+offset)}|² helper (offset 1 for AR denominators)
  let re = 0;
  let im = 0;
  coefs.forEach((c, k) => {
    re += c * Math.cos(w * (k + offset));
    im -= c * Math.sin(w * (k + offset));
  });
  return sign === 0 ? re * re + im * im : (1 - re) * (1 - re) + im * im;
}

/** True one-sided PSD of the simulated signal at frequency f (Hz). */
export function arPSD(spec: ARSpec, f: number): number {
  const w = (2 * Math.PI * f) / spec.sfreq;
  let p = 0;
  for (const c of spec.components) p += (c.sigma * c.sigma) / polyResponse2(c.a, w, 1, 1);
  if (spec.filter) p *= polyResponse2(spec.filter.b, w, 0, 0) / polyResponse2(spec.filter.a, w, 0, 0);
  return (2 / spec.sfreq) * (p + spec.whiteSigma * spec.whiteSigma);
}

/** Direct-form IIR filter (scipy.signal.lfilter with a[0] = 1). */
export function lfilter(b: number[], a: number[], x: ArrayLike<number>): Float64Array {
  const y = new Float64Array(x.length);
  for (let n = 0; n < x.length; n++) {
    let v = 0;
    for (let k = 0; k < b.length; k++) if (n - k >= 0) v += b[k] * x[n - k];
    for (let k = 1; k < a.length; k++) if (n - k >= 0) v -= a[k] * y[n - k];
    y[n] = v / a[0];
  }
  return y;
}

/** One realization of n samples (after a burn-in so the processes are stationary). */
export function simulateAR(spec: ARSpec, n: number, randn: () => number, burnIn = 2000): Float64Array {
  const total = n + burnIn;
  const sum = new Float64Array(total);
  for (const c of spec.components) {
    const p = c.a.length;
    const x = new Float64Array(total);
    for (let t = 0; t < total; t++) {
      let v = c.sigma * randn();
      for (let k = 1; k <= p; k++) if (t - k >= 0) v += c.a[k - 1] * x[t - k];
      x[t] = v;
      sum[t] += v;
    }
  }
  const y = spec.filter ? lfilter(spec.filter.b, spec.filter.a, sum) : sum;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = y[burnIn + i] + spec.whiteSigma * randn();
  return out;
}

/* ---------- Multitaper with Thomson's adaptive weights (MNE adaptive=True) ---------- */

export interface MultitaperResult {
  freqs: Float64Array;
  psd: Float64Array;
  nTapers: number;
}

export interface TaperSet {
  n: number;
  tapers: Float64Array[];
  /** Concentrations λk of the kept tapers. */
  lam: number[];
}

/** The DPSS tapers MNE keeps (concentration > 0.9) for n samples and a full bandwidth in Hz. */
export function multitaperTapers(n: number, sfreq: number, bandwidth: number): TaperSet {
  const halfNbw = (bandwidth * n) / (2 * sfreq);
  const kMax = Math.max(1, Math.floor(2 * halfNbw));
  const all = dpss(n, halfNbw, kMax, false);
  const idx = all.ratios.map((_, i) => i).filter((i) => all.ratios[i] > 0.9);
  const keep = idx.length ? idx : [0];
  return { n, tapers: keep.map((i) => all.tapers[i]), lam: keep.map((i) => all.ratios[i]) };
}

/**
 * Multitaper PSD with MNE's taper selection (tapers with concentration > 0.9), non-adaptive
 * (eigenvalue weights) or adaptive (Thomson's iterative weights), normalization="full".
 */
export function multitaperPSD(x: ArrayLike<number>, sfreq: number, bandwidth: number, adaptive: boolean): MultitaperResult {
  return multitaperWithTapers(x, sfreq, multitaperTapers(x.length, sfreq, bandwidth), adaptive);
}

/** As multitaperPSD, with tapers computed once (e.g. for many realizations of the same length). */
export function multitaperWithTapers(x: ArrayLike<number>, sfreq: number, set: TaperSet, adaptive: boolean): MultitaperResult {
  const n = x.length;
  if (n !== set.n) throw new Error('taper length does not match the signal');
  const lam = set.lam;
  const K = lam.length;
  const nF = Math.floor(n / 2) + 1;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  // |X_k(f)|² per taper, with MNE's 1/√2 on DC and Nyquist (squared: 1/2)
  const P = set.tapers.map((t) => {
    const re = new Float64Array(n);
    const im = new Float64Array(n);
    for (let i = 0; i < n; i++) re[i] = (x[i] - mean) * t[i];
    dft(re, im);
    const p = new Float64Array(nF);
    for (let b = 0; b < nF; b++) {
      p[b] = re[b] * re[b] + im[b] * im[b];
      if (b === 0 || (n % 2 === 0 && b === nF - 1)) p[b] /= 2;
    }
    return p;
  });
  const psd = new Float64Array(nF);
  const lamSum = lam.reduce((s, v) => s + v, 0);
  for (let b = 0; b < nF; b++) {
    let s = 0;
    for (let k = 0; k < K; k++) s += lam[k] * P[k][b];
    psd[b] = (2 * s) / lamSum;
  }
  if (adaptive && K >= 3) {
    // Signal variance from the eigenvalue-weighted estimate (trapezoid rule, as MNE).
    let trap = 0;
    for (let b = 0; b < nF; b++) trap += (b === 0 || b === nF - 1 ? 0.5 : 1) * psd[b];
    const variance = (trap * (Math.PI / nF)) / (2 * Math.PI);
    const rt = lam.map(Math.sqrt);
    const iter = new Float64Array(nF);
    for (let b = 0; b < nF; b++) iter[b] = (2 * (lam[0] * P[0][b] + lam[1] * P[1][b])) / (lam[0] + lam[1]);
    const d = lam.map(() => new Float64Array(nF));
    const err = lam.map(() => new Float64Array(nF));
    for (let it = 0; it < 150; it++) {
      for (let k = 0; k < K; k++)
        for (let b = 0; b < nF; b++) {
          const v = (iter[b] / (lam[k] * iter[b] + (1 - lam[k]) * variance)) * rt[k];
          err[k][b] -= v;
          d[k][b] = v;
        }
      let worst = 0;
      for (let b = 0; b < nF; b++) {
        let e = 0;
        for (let k = 0; k < K; k++) e += err[k][b] * err[k][b];
        worst = Math.max(worst, e / K);
      }
      if (worst < 1e-10) break;
      for (let b = 0; b < nF; b++) {
        let num = 0;
        let den = 0;
        for (let k = 0; k < K; k++) {
          num += d[k][b] * d[k][b] * P[k][b];
          den += d[k][b] * d[k][b];
        }
        iter[b] = (2 * num) / den;
      }
      for (let k = 0; k < K; k++) err[k].set(d[k]);
    }
    psd.set(iter);
  }
  for (let b = 0; b < nF; b++) psd[b] /= sfreq;
  const freqs = Float64Array.from({ length: nF }, (_, k) => (k * sfreq) / n);
  return { freqs, psd, nTapers: K };
}

/* ---------- Resolution ---------- */

/** Equivalent noise bandwidth (Hz) of a data window: fs · Σw² / (Σw)². */
export function enbw(w: ArrayLike<number>, sfreq: number): number {
  let s1 = 0;
  let s2 = 0;
  for (let i = 0; i < w.length; i++) (s1 += w[i]), (s2 += w[i] * w[i]);
  return (sfreq * s2) / (s1 * s1);
}

/**
 * Equivalent noise bandwidth (Hz) of the eigenvalue-weighted multitaper spectral window:
 * area of the averaged spectral window divided by its value at 0 Hz.
 */
export function multitaperENBW(n: number, sfreq: number, bandwidth: number): number {
  const halfNbw = (bandwidth * n) / (2 * sfreq);
  const kMax = Math.max(1, Math.floor(2 * halfNbw));
  const all = dpss(n, halfNbw, kMax, false);
  let area = 0;
  let peak = 0;
  let lamSum = 0;
  all.ratios.forEach((lam, k) => {
    if (lam <= 0.9 && k > 0) return;
    let s1 = 0;
    let s2 = 0;
    for (const v of all.tapers[k]) (s1 += v), (s2 += v * v);
    area += lam * s2;
    peak += lam * s1 * s1;
    lamSum += lam;
  });
  return lamSum ? (sfreq * area) / peak : NaN;
}
