/**
 * Small models for the design-recording/hardware page:
 *  - how a common-mode voltage on the body becomes differential interference (impedance mismatch
 *    with a finite amplifier input impedance, the amplifier's own CMRR, currents coupled into
 *    passive leads), after Huhta & Webster (1973) and Metting van Rijn et al. (1990);
 *  - the response of a k-th order sinc (CIC) anti-aliasing filter, as in delta-sigma converters;
 *  - the effect of low-frequency (skin-potential) noise and of a high-pass filter on a
 *    baseline-corrected mean-amplitude ERP measure, in the spirit of Kappenman & Luck (2010).
 */
import { fft, ifft } from './fft';

/* ---------------------------------------------------------------------------------------------
 * 1. Common-mode interference
 * ------------------------------------------------------------------------------------------- */

export interface InterferenceParams {
  /** Electrode–skin impedance of the two inputs at the line frequency (Ω), treated as resistive. */
  ze1: number;
  ze2: number;
  /** Amplifier input impedance to its common (Ω), the same for both inputs. */
  zin: number;
  /** Common-mode voltage of the body relative to the amplifier common (V, amplitude). */
  vcm: number;
  /** The amplifier's own common-mode rejection ratio (dB). */
  cmrrDb: number;
  /** Line-frequency current coupled into each passive lead (A); 0 for active electrodes. */
  leadCurrent: number;
}

export interface InterferenceResult {
  /** Differential voltage from the impedance mismatch (potential divider), V. */
  divider: number;
  /** Differential voltage from the amplifier's finite CMRR, V. */
  amplifier: number;
  /** Differential voltage from lead currents flowing through unequal electrode impedances, V. */
  leads: number;
  /** Sum of the three (an upper bound: their phases need not agree), V. */
  total: number;
  /** Effective common-mode rejection of the whole system, 20·log10(vcm / total), dB. */
  systemCmrrDb: number;
}

/**
 * Each input sees the body's common-mode voltage through a potential divider formed by its
 * electrode impedance and the amplifier's input impedance: v_i = vcm · zin / (zin + ze_i).
 * The amplifier amplifies v_1 − v_2, so unequal electrode impedances turn part of vcm into a
 * differential signal: vcm · zin · (ze2 − ze1) / ((zin + ze1)(zin + ze2)) ≈ vcm · Δze / zin.
 */
export function interference(p: InterferenceParams): InterferenceResult {
  const divider = Math.abs((p.vcm * p.zin * (p.ze2 - p.ze1)) / ((p.zin + p.ze1) * (p.zin + p.ze2)));
  const amplifier = p.vcm / 10 ** (p.cmrrDb / 20);
  const leads = p.leadCurrent * Math.abs(p.ze1 - p.ze2);
  const total = divider + amplifier + leads;
  return { divider, amplifier, leads, total, systemCmrrDb: 20 * Math.log10(p.vcm / total) };
}

/* ---------------------------------------------------------------------------------------------
 * 2. Sinc anti-aliasing filter
 * ------------------------------------------------------------------------------------------- */

/** Amplitude response |sin(πf/fs) / (πf/fs)|^order of an order-k sinc filter at output rate fs. */
export function sincResponse(f: number, fs: number, order: number): number {
  const x = (Math.PI * f) / fs;
  return x === 0 ? 1 : Math.abs(Math.sin(x) / x) ** order;
}

/** Frequency (Hz) where the order-k sinc response falls to a given amplitude (bisection). */
export function sincFrequencyAt(amplitude: number, fs: number, order: number): number {
  let lo = 0;
  let hi = fs; // first zero
  for (let i = 0; i < 80; i++) {
    const mid = (lo + hi) / 2;
    if (sincResponse(mid, fs, order) > amplitude) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

/* ---------------------------------------------------------------------------------------------
 * 3. Low-frequency noise, high-pass filters and a mean-amplitude ERP measure
 * ------------------------------------------------------------------------------------------- */

export type SkinCondition = 'low' | 'highCool' | 'highWarm';

/**
 * Skin-potential noise level (µV²·Hz, the K of K / (f² + f0²)) per condition. Illustrative values,
 * chosen so that without filtering the high-impedance conditions need about 2.5 and 3.2 times
 * as many trials as the low-impedance one (Kappenman & Luck, 2010, found roughly three times as
 * many: about 35 instead of about 12 trials for 80% power). See __tests__/hardware.test.ts.
 */
export const SKIN_K: Record<SkinCondition, number> = { low: 0, highCool: 6.2, highWarm: 9.1 };
/** Corner frequency of the skin-potential spectrum (Hz). */
export const SKIN_F0 = 0.01;

/** One-sided noise power spectral density (µV²/Hz): background EEG plus skin potentials. */
export function noisePsd(f: number, cond: SkinCondition): number {
  const background = 30 / (1 + f) + 0.05;
  return background + SKIN_K[cond] / (f * f + SKIN_F0 * SKIN_F0);
}

/**
 * Amplitude response of a zero-phase (forward-backward) second-order Butterworth high-pass with a
 * half-amplitude cut-off fc: 1 / (1 + (fc/f)^4), i.e. −24 dB/octave below fc. fc = 0: no filter.
 */
export function highPassResponse(f: number, fc: number): number {
  if (fc <= 0) return 1;
  if (f <= 0) return 0;
  return 1 / (1 + (fc / f) ** 4);
}

export interface MeasureWindows {
  /** Measurement window (s). */
  win: [number, number];
  /** Baseline window (s). */
  base: [number, number];
}

/** Kappenman & Luck (2010): mean 350–650 ms minus the mean of the 400 ms before the stimulus. */
export const KL_WINDOWS: MeasureWindows = { win: [0.35, 0.65], base: [-0.4, 0] };

const sinc = (x: number) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));

/** |W(f)|² of the measure "mean over win minus mean over base" (continuous time). */
export function measureGain2(f: number, w: MeasureWindows = KL_WINDOWS): number {
  const box = (a: number, b: number): [number, number] => {
    const s = sinc(f * (b - a));
    const ph = -Math.PI * f * (a + b);
    return [s * Math.cos(ph), s * Math.sin(ph)];
  };
  const [r1, i1] = box(w.win[0], w.win[1]);
  const [r2, i2] = box(w.base[0], w.base[1]);
  return (r1 - r2) ** 2 + (i1 - i2) ** 2;
}

/** Log-spaced frequencies for the noise integrals. */
export function logFreqs(fmin = 1e-4, fmax = 100, n = 4000): Float64Array {
  const out = new Float64Array(n);
  const a = Math.log(fmin);
  const b = Math.log(fmax);
  for (let i = 0; i < n; i++) out[i] = Math.exp(a + ((b - a) * i) / (n - 1));
  return out;
}

const FREQS = logFreqs();

/** Variance (µV²) of the measure for any one-sided noise PSD: ∫ S(f) · H(f)² · |W(f)|² df. */
export function measureVar(psd: (f: number) => number, fc: number, w: MeasureWindows = KL_WINDOWS): number {
  let acc = 0;
  let prev = 0;
  for (let i = 0; i < FREQS.length; i++) {
    const f = FREQS[i];
    const h = highPassResponse(f, fc);
    const v = psd(f) * h * h * measureGain2(f, w);
    if (i > 0) acc += 0.5 * (v + prev) * (f - FREQS[i - 1]);
    prev = v;
  }
  return acc;
}

/** Variance (µV²) of the single-trial measure in one condition, after the high-pass. */
export function measureNoiseVar(cond: SkinCondition, fc: number, w: MeasureWindows = KL_WINDOWS): number {
  return measureVar((f) => noisePsd(f, cond), fc, w);
}

/** The simulated P3 difference wave (target − standard), µV, at time t (s). */
export function p3Wave(t: number): number {
  // A positive wave peaking at 450 ms (9 µV), half-amplitude width 0.26 s; its shape is chosen so
  // that a 1-Hz high-pass roughly halves its peak, as Kappenman & Luck (2010, Fig. 7) report.
  if (t <= 0.3) return 0;
  const x = (t - 0.3) / 0.3;
  return (9 * x ** 2 * Math.exp(4 * (1 - x))) / (0.25 * Math.E ** 2);
}

export interface FilteredWave {
  t: number[];
  raw: number[];
  filtered: number[];
}

const WAVE_FS = 100;
const WAVE_N = 8192; // 81.92 s: frequency resolution 0.012 Hz
const WAVE_T0 = 40; // stimulus at 40 s

/** The P3 difference wave before and after the zero-phase high-pass, from −0.5 to 1.5 s. */
export function filteredP3(fc: number): FilteredWave {
  const re = new Float64Array(WAVE_N);
  const im = new Float64Array(WAVE_N);
  for (let i = 0; i < WAVE_N; i++) re[i] = p3Wave(i / WAVE_FS - WAVE_T0);
  const raw = Array.from(re);
  fft(re, im);
  for (let k = 0; k < WAVE_N; k++) {
    const f = (Math.min(k, WAVE_N - k) * WAVE_FS) / WAVE_N;
    const h = highPassResponse(f, fc);
    re[k] *= h;
    im[k] *= h;
  }
  ifft(re, im);
  const i0 = Math.round((WAVE_T0 - 0.5) * WAVE_FS);
  const i1 = Math.round((WAVE_T0 + 1.5) * WAVE_FS);
  const t: number[] = [];
  const r: number[] = [];
  const fl: number[] = [];
  for (let i = i0; i <= i1; i++) {
    t.push(Math.round((i / WAVE_FS - WAVE_T0) * 1000) / 1000);
    r.push(raw[i]);
    fl.push(re[i]);
  }
  return { t, raw: r, filtered: fl };
}

/** The measure applied to a waveform sampled at times t (s). */
export function measureWave(t: number[], y: number[], w: MeasureWindows = KL_WINDOWS): number {
  const mean = (a: number, b: number) => {
    let s = 0;
    let n = 0;
    for (let i = 0; i < t.length; i++)
      if (t[i] >= a - 1e-9 && t[i] < b - 1e-9) {
        s += y[i];
        n++;
      }
    return s / n;
  };
  return mean(w.win[0], w.win[1]) - mean(w.base[0], w.base[1]);
}

export interface TrialCost {
  /** SD of the single-trial measure (µV). */
  noiseSd: number;
  /** The measured effect after filtering (µV). */
  effect: number;
  /** Trials needed relative to low impedance without a filter: (σ/δ)² / (σ₀/δ₀)². */
  trialRatio: number;
}

/** Noise, effect and relative trial cost of one condition and filter. */
export function trialCost(cond: SkinCondition, fc: number): TrialCost {
  const noiseSd = Math.sqrt(measureNoiseVar(cond, fc));
  const w = filteredP3(fc);
  const effect = measureWave(w.t, w.filtered);
  const ref = filteredP3(0);
  const effect0 = measureWave(ref.t, ref.raw);
  const noise0 = Math.sqrt(measureNoiseVar('low', 0));
  return { noiseSd, effect, trialRatio: (noiseSd / effect) ** 2 / (noise0 / effect0) ** 2 };
}
