/**
 * Amplitude-envelope correlation (AEC) between band-limited signals, as mne-connectivity's
 * envelope_correlation computes it: plain (Bruns et al. 2000) or with pairwise orthogonalization
 * (Hipp et al. 2012), on amplitude or log power, with the absolute value taken before the two
 * directions are averaged (mne-connectivity's default). The pairwise building block lives in
 * sourceAnalysis.ts (envelopeCorrelation); this file adds the matrix form, the band-pass +
 * analytic signal step and a few helpers for the demos.
 */
import { mneFir, firFilter } from './filterDesign';
import { analyticFFT } from './simulate';

export interface Analytic {
  re: Float64Array;
  im: Float64Array;
}

/**
 * Band-pass (MNE's default FIR, zero phase) then the analytic signal through an FFT zero-padded
 * to the next power of two, i.e. raw.filter(l, h) then raw.apply_hilbert(n_fft=2**k).
 */
export function bandAnalytic(x: ArrayLike<number>, sfreq: number, lFreq: number, hFreq: number): Analytic {
  const design = mneFir({ sfreq, lFreq, hFreq });
  const y = firFilter(design.h, x, 'zero');
  return analyticFFT(y);
}

function demeanNorm(v: Float64Array): number {
  let m = 0;
  for (let i = 0; i < v.length; i++) m += v[i];
  m /= v.length;
  let s = 0;
  for (let i = 0; i < v.length; i++) {
    v[i] -= m;
    s += v[i] * v[i];
  }
  return Math.sqrt(s) || 1;
}

export interface AecOptions {
  /** false: plain AEC; 'pairwise': Hipp et al. (2012) orthogonalization. */
  orthogonalize?: false | 'pairwise';
  /** Correlate log power (log |·|²) instead of amplitude. */
  log?: boolean;
  /** Absolute value of each direction before averaging (orthogonalized only); default true. */
  absolute?: boolean;
}

/**
 * Envelope correlation matrix (n×n, row-major, symmetric), one segment. Orthogonalized entry
 * [i, j] before symmetrizing: corr(|Im(x_i x̄_j)| / |x_j|, |x_j|), x_i orthogonalized to x_j.
 */
export function aecMatrix(signals: Analytic[], opts: AecOptions = {}): Float64Array {
  const n = signals.length;
  const T = signals[0].re.length;
  const orth = opts.orthogonalize === 'pairwise';
  const absolute = opts.absolute ?? true;
  const f = opts.log ? (a: number) => Math.log(a * a) : (a: number) => a;
  const mag = signals.map((s) => {
    const m = new Float64Array(T);
    for (let t = 0; t < T; t++) m[t] = Math.hypot(s.re[t], s.im[t]);
    return m;
  });
  const magF = mag.map((m) => m.map(f));
  const magStd = magF.map((m) => demeanNorm(m));
  const C = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let a: Float64Array;
      let sa: number;
      if (!orth) {
        a = magF[i];
        sa = magStd[i];
      } else if (i === j) {
        C[i * n + j] = 0; // mne-connectivity: constant after protection, so 0
        continue;
      } else {
        a = new Float64Array(T);
        const si = signals[i];
        const sj = signals[j];
        for (let t = 0; t < T; t++) {
          // Im(x_i · conj(x_j) / |x_j|)
          const im = si.im[t] * sj.re[t] - si.re[t] * sj.im[t];
          a[t] = f(Math.abs(im) / mag[j][t]);
        }
        sa = demeanNorm(a);
      }
      const b = magF[j];
      let s = 0;
      for (let t = 0; t < T; t++) s += a[t] * b[t];
      C[i * n + j] = s / (sa * magStd[j]);
    }
  }
  if (orth) {
    const S = new Float64Array(n * n);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        const a = absolute ? Math.abs(C[i * n + j]) : C[i * n + j];
        const b = absolute ? Math.abs(C[j * n + i]) : C[j * n + i];
        S[i * n + j] = (a + b) / 2;
      }
    return S;
  }
  return C;
}

/** Fisher z of a correlation. */
export const fisherZ = (r: number) => 0.5 * Math.log((1 + r) / (1 - r));

/** Envelope (|analytic|) of a signal. */
export function envelopeOf(a: Analytic): Float64Array {
  const out = new Float64Array(a.re.length);
  for (let t = 0; t < out.length; t++) out[t] = Math.hypot(a.re[t], a.im[t]);
  return out;
}
