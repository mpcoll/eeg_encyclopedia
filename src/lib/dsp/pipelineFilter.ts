/**
 * MNE-Python's default FIR filter (mne.filter.filter_data with method='fir', phase='zero',
 * fir_window='hamming', fir_design='firwin', transition bandwidths and filter length 'auto'),
 * reimplemented for the browser. Used by the preprocessing pipeline-order and epoching demos.
 * Tested against MNE 1.13 in __tests__/pipelineFilter.test.ts.
 */
import { fft, ifft, nextPow2 } from './fft';

const HAMMING_LENGTH_FACTOR = 3.3;

/** Symmetric Hamming window (scipy.signal.get_window('hamming', n, fftbins=False)). */
function hamming(n: number): Float64Array {
  const w = new Float64Array(n);
  if (n === 1) {
    w[0] = 1;
    return w;
  }
  for (let i = 0; i < n; i++) w[i] = 0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (n - 1));
  return w;
}

const sinc = (x: number) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));

/** scipy.signal.firwin(n, cutoff, window='hamming', pass_zero=True, fs=2): a low-pass, cutoff in (0, 1). */
function firwinLowpass(n: number, cutoff: number): Float64Array {
  const w = hamming(n);
  const alpha = (n - 1) / 2;
  const h = new Float64Array(n);
  let s = 0;
  for (let i = 0; i < n; i++) {
    h[i] = cutoff * sinc(cutoff * (i - alpha)) * w[i];
    s += h[i];
  }
  for (let i = 0; i < n; i++) h[i] /= s;
  return h;
}

export interface FirKernel {
  h: Float64Array;
  /** Transition bandwidths (Hz) MNE chooses with 'auto'. */
  lTrans: number | null;
  hTrans: number | null;
  /** -6 dB cut-off frequencies of the zero-phase filter (Hz). */
  lCutoff: number | null;
  hCutoff: number | null;
}

/** Odd length for a transition (MNE's _firwin_design): round(3.3 / (delta f / fs)), made odd. */
function transitionLength(deltaHz: number, sfreq: number): number {
  const n = Math.round(HAMMING_LENGTH_FACTOR / (deltaHz / sfreq));
  return n + (1 - (n % 2));
}

/**
 * The kernel MNE builds for a high-pass (lFreq only), low-pass (hFreq only) or band-pass filter.
 * Frequencies in Hz; lFreq is the lower pass-band edge and hFreq the upper one, as in MNE.
 */
export function mneFirKernel(sfreq: number, lFreq: number | null, hFreq: number | null): FirKernel {
  if (lFreq === null && hFreq === null) return { h: Float64Array.of(1), lTrans: null, hTrans: null, lCutoff: null, hCutoff: null };
  const nyq = sfreq / 2;
  const lTrans = lFreq !== null ? Math.min(Math.max(0.25 * lFreq, 2), lFreq) : null;
  const hTrans = hFreq !== null ? Math.min(Math.max(0.25 * hFreq, 2), nyq - hFreq) : null;
  const minTrans = Math.min(lTrans ?? Infinity, hTrans ?? Infinity);
  let N = Math.max(Math.ceil((HAMMING_LENGTH_FACTOR / minTrans) * sfreq), 1);
  N += (N - 1) % 2;
  const h = new Float64Array(N);
  // Pieces as in MNE: "all up" delta for a high-pass, plus or minus centred low-passes.
  if (hFreq === null) h[(N - 1) / 2] = 1;
  const add = (cutHz: number, deltaHz: number, sign: 1 | -1) => {
    const n = transitionLength(deltaHz, sfreq);
    if (n > N) throw new Error('filter too short for the transition band');
    const lp = firwinLowpass(n, cutHz / nyq);
    const off = (N - n) / 2;
    for (let i = 0; i < n; i++) h[off + i] += sign * lp[i];
  };
  if (hFreq !== null) add(hFreq + hTrans! / 2, hTrans!, 1);
  if (lFreq !== null) add(lFreq - lTrans! / 2, lTrans!, -1);
  return {
    h,
    lTrans,
    hTrans,
    lCutoff: lFreq !== null ? lFreq - lTrans! / 2 : null,
    hCutoff: hFreq !== null ? hFreq + hTrans! / 2 : null,
  };
}

/** MNE's 'reflect_limited' padding: odd reflection about the end samples, zeros beyond the signal length. */
function padReflectLimited(x: ArrayLike<number>, nPad: number): Float64Array {
  const n = x.length;
  const out = new Float64Array(n + 2 * nPad);
  const r = Math.min(nPad, n - 1);
  const zl = nPad - r;
  for (let k = 1; k <= r; k++) out[zl + r - k] = 2 * x[0] - x[k];
  for (let i = 0; i < n; i++) out[nPad + i] = x[i];
  for (let k = 1; k <= r; k++) out[nPad + n - 1 + k] = 2 * x[n - 1] - x[n - 1 - k];
  return out;
}

/** numpy's pad(mode='edge'): the end samples repeated. */
function padEdge(x: ArrayLike<number>, nPad: number): Float64Array {
  const n = x.length;
  const out = new Float64Array(n + 2 * nPad);
  out.fill(x[0], 0, nPad);
  for (let i = 0; i < n; i++) out[nPad + i] = x[i];
  out.fill(x[n - 1], nPad + n);
  return out;
}

/**
 * MNE's padding modes: 'reflect_limited' is the default of filter_data and Raw.filter, 'edge' the
 * default of Epochs.filter and Evoked.filter.
 */
export type FilterPad = 'reflect_limited' | 'edge';

/** Zero-phase application of a symmetric odd-length kernel, with MNE's padding (FFT convolution). */
export function firZeroPhase(x: ArrayLike<number>, h: Float64Array, pad: FilterPad = 'reflect_limited'): Float64Array {
  const n = x.length;
  const N = h.length;
  if (N === 1) return Float64Array.from(x, (v) => v * h[0]);
  const nEdge = Math.max(Math.min(N, n) - 1, 0);
  const xp = pad === 'edge' ? padEdge(x, nEdge) : padReflectLimited(x, nEdge);
  const L = nextPow2(xp.length + N - 1);
  const ar = new Float64Array(L);
  const ai = new Float64Array(L);
  const br = new Float64Array(L);
  const bi = new Float64Array(L);
  ar.set(xp);
  br.set(h);
  fft(ar, ai);
  fft(br, bi);
  for (let k = 0; k < L; k++) {
    const re = ar[k] * br[k] - ai[k] * bi[k];
    const im = ar[k] * bi[k] + ai[k] * br[k];
    ar[k] = re;
    ai[k] = im;
  }
  ifft(ar, ai);
  const out = new Float64Array(n);
  const shift = nEdge + (N - 1) / 2;
  for (let i = 0; i < n; i++) out[i] = ar[i + shift];
  return out;
}

/**
 * mne.filter.filter_data(x, sfreq, l_freq, h_freq) with the default FIR settings; pad 'edge'
 * gives what Epochs.filter and Evoked.filter do by default.
 */
export function mneFilter(x: ArrayLike<number>, sfreq: number, lFreq: number | null, hFreq: number | null, pad: FilterPad = 'reflect_limited'): Float64Array {
  return firZeroPhase(x, mneFirKernel(sfreq, lFreq, hFreq).h, pad);
}
