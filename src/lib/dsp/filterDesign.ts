/**
 * Digital filter design and application, following MNE-Python 1.13 (mne.filter) and SciPy.
 *
 * - FIR: MNE's default design (fir_design='firwin', Hamming window, automatic transition
 *   bandwidths and filter length), built exactly as mne.filter._firwin_design does.
 * - IIR: Butterworth filters as second-order sections (scipy.signal.butter(..., output='sos')).
 * - Application: zero-phase FIR (MNE phase='zero', one pass with a symmetric filter), causal
 *   minimum-phase FIR (phase='minimum'), zero-phase IIR (sosfiltfilt, forward and backward) and
 *   causal IIR (phase='forward'), with MNE's 'reflect_limited' edge padding.
 *
 * Tested against MNE/SciPy in __tests__/filterDesign.test.ts (fixtures from
 * data/scripts/make_filter_fixtures.py).
 */
import { fft, ifft, nextPow2 } from './fft';

export type FirWindow = 'hamming' | 'hann' | 'blackman';
/** MNE's _length_factors: filter length ≈ factor / transition bandwidth. */
export const LENGTH_FACTORS: Record<FirWindow, number> = { hann: 3.1, hamming: 3.3, blackman: 5.0 };
/** Passband ripple and stopband attenuation of firwin designs with each window (MNE's _fir_window_dict). */
export const WINDOW_SPECS: Record<FirWindow, { ripple: number; attenuation: number }> = {
  hann: { ripple: 0.0546, attenuation: 44 },
  hamming: { ripple: 0.0194, attenuation: 53 },
  blackman: { ripple: 0.0017, attenuation: 74 },
};

/* ---------------------------------------------------------------- windows & firwin */

/** Symmetric window of length n (scipy.signal.get_window(..., fftbins=False)). */
export function firWindow(name: FirWindow, n: number): Float64Array {
  const w = new Float64Array(n);
  if (n === 1) {
    w[0] = 1;
    return w;
  }
  for (let i = 0; i < n; i++) {
    const c = (2 * Math.PI * i) / (n - 1);
    w[i] = name === 'hamming' ? 0.54 - 0.46 * Math.cos(c) : name === 'hann' ? 0.5 - 0.5 * Math.cos(c) : 0.42 - 0.5 * Math.cos(c) + 0.08 * Math.cos(2 * c);
  }
  return w;
}

function sinc(x: number): number {
  if (x === 0) return 1;
  const p = Math.PI * x;
  return Math.sin(p) / p;
}

/** scipy.signal.firwin(n, cutoff, window, pass_zero=True, fs=2): low-pass, cutoff relative to Nyquist (0–1). */
export function firwinLowpass(n: number, cutoff: number, window: FirWindow = 'hamming'): Float64Array {
  const h = new Float64Array(n);
  const alpha = 0.5 * (n - 1);
  const w = firWindow(window, n);
  let s = 0;
  for (let i = 0; i < n; i++) {
    h[i] = cutoff * sinc(cutoff * (i - alpha)) * w[i];
    s += h[i];
  }
  for (let i = 0; i < n; i++) h[i] /= s; // unit gain at 0 Hz
  return h;
}

/* ---------------------------------------------------------------- MNE FIR design */

export interface FirSpec {
  sfreq: number;
  /** High-pass edge (Hz); null for none. */
  lFreq: number | null;
  /** Low-pass edge (Hz); null for none. */
  hFreq: number | null;
  /** Transition bandwidths (Hz); 'auto' uses MNE's rules. */
  lTrans?: number | 'auto';
  hTrans?: number | 'auto';
  window?: FirWindow;
  /** Filter length in samples; 'auto' uses MNE's rule. */
  filterLength?: number | 'auto';
}

export interface FirDesign {
  h: Float64Array;
  /** Filter length (samples). */
  n: number;
  lTrans: number | null;
  hTrans: number | null;
  /** Stop-band edges (Hz). */
  lStop: number | null;
  hStop: number | null;
  /** −6 dB cutoff frequencies (Hz), the middle of each transition band. */
  lCutoff: number | null;
  hCutoff: number | null;
  /** Gain control points (Hz) and gains, as passed to the design by MNE. */
  freq: number[];
  gain: number[];
}

/** MNE's automatic transition bandwidths. */
export function autoTransitions(sfreq: number, lFreq: number | null, hFreq: number | null) {
  return {
    lTrans: lFreq == null ? null : Math.min(Math.max(0.25 * lFreq, 2), lFreq),
    hTrans: hFreq == null ? null : Math.min(Math.max(0.25 * hFreq, 2), sfreq / 2 - hFreq),
  };
}

/** MNE's automatic filter length (samples, odd) for the narrowest transition band. */
export function autoFilterLength(sfreq: number, minTrans: number, window: FirWindow = 'hamming'): number {
  // filter_length = f'{factor / trans}s' → ceil(seconds * sfreq), made odd (twice: _to_samples and _triage)
  let n = Math.max(Math.ceil((LENGTH_FACTORS[window] / minTrans) * sfreq), 1);
  n += (n - 1) % 2;
  return n;
}

/**
 * mne.filter._firwin_design: start from all-pass or all-stop and add/subtract one firwin low-pass
 * per gain change, each with the length its own transition band requires, centred in n taps.
 * `freq` in Hz from 0 to Nyquist, gains 0 or 1.
 */
export function firwinDesign(n: number, freqHz: number[], gain: number[], window: FirWindow, sfreq: number): Float64Array {
  if (n % 2 !== 1) throw new Error('firwinDesign: n must be odd');
  const nyq = sfreq / 2;
  const freq = freqHz.map((f) => f / nyq);
  const h = new Float64Array(n);
  let prevFreq = freq[freq.length - 1];
  let prevGain = gain[gain.length - 1];
  if (prevGain === 1) h[(n - 1) / 2] = 1;
  for (let k = freq.length - 2; k >= 0; k--) {
    const thisFreq = freq[k];
    const thisGain = gain[k];
    if (thisGain !== prevGain) {
      const transition = (prevFreq - thisFreq) / 2;
      let thisN = Math.round(LENGTH_FACTORS[window] / transition);
      thisN += 1 - (thisN % 2);
      if (thisN > n) throw new Error(`firwinDesign: length ${n} too short for the transition band (needs ${thisN})`);
      const lp = firwinLowpass(thisN, (prevFreq + thisFreq) / 2, window);
      const off = (n - thisN) / 2;
      for (let i = 0; i < thisN; i++) h[off + i] += thisGain === 0 ? -lp[i] : lp[i];
    }
    prevGain = thisGain;
    prevFreq = thisFreq;
  }
  return h;
}

/** MNE's default FIR filter (mne.filter.create_filter(method='fir', fir_design='firwin')). */
export function mneFir(spec: FirSpec): FirDesign {
  const { sfreq, lFreq, hFreq } = spec;
  const window = spec.window ?? 'hamming';
  const auto = autoTransitions(sfreq, lFreq, hFreq);
  const lTrans = lFreq == null ? null : spec.lTrans == null || spec.lTrans === 'auto' ? auto.lTrans : spec.lTrans;
  const hTrans = hFreq == null ? null : spec.hTrans == null || spec.hTrans === 'auto' ? auto.hTrans : spec.hTrans;
  const nyq = sfreq / 2;
  const lStop = lFreq == null ? null : lFreq - (lTrans as number);
  const hStop = hFreq == null ? null : hFreq + (hTrans as number);
  if (lStop != null && lStop < 0) throw new Error('Lower stop frequency negative');
  if (hStop != null && hStop > nyq) throw new Error('Upper stop frequency above Nyquist');
  let n: number;
  if (spec.filterLength == null || spec.filterLength === 'auto') {
    n = autoFilterLength(sfreq, Math.min(lTrans ?? Infinity, hTrans ?? Infinity), window);
  } else {
    n = spec.filterLength;
    n += (n - 1) % 2;
  }
  let freq: number[];
  let gain: number[];
  if (lFreq != null && hFreq != null) {
    freq = [lStop!, lFreq, hFreq, hStop!];
    gain = [0, 1, 1, 0];
    if (hStop !== nyq) {
      freq.push(nyq);
      gain.push(0);
    }
    if (lStop !== 0) {
      freq.unshift(0);
      gain.unshift(0);
    }
  } else if (lFreq != null) {
    freq = [lStop!, lFreq, nyq];
    gain = [0, 1, 1];
    if (lStop !== 0) {
      freq.unshift(0);
      gain.unshift(0);
    }
  } else if (hFreq != null) {
    freq = [0, hFreq, hStop!];
    gain = [1, 1, 0];
    if (hStop !== nyq) {
      freq.push(nyq);
      gain.push(0);
    }
  } else {
    throw new Error('mneFir: no band edge given');
  }
  const h = firwinDesign(n, freq, gain, window, sfreq);
  return {
    h,
    n,
    lTrans,
    hTrans,
    lStop,
    hStop,
    lCutoff: lFreq == null ? null : lFreq - (lTrans as number) / 2,
    hCutoff: hFreq == null ? null : hFreq + (hTrans as number) / 2,
    freq,
    gain,
  };
}

/**
 * MNE's FIR notch filter (mne.filter.notch_filter, method='fir'): one stop band per frequency,
 * notch width freqs/200 by default and a 1 Hz total transition (0.5 Hz on each side).
 */
export function mneNotch(sfreq: number, freqs: number[], opts: { notchWidths?: number[]; transBandwidth?: number; window?: FirWindow } = {}): FirDesign {
  const window = opts.window ?? 'hamming';
  const tb2 = (opts.transBandwidth ?? 1) / 2;
  const widths = opts.notchWidths ?? freqs.map((f) => f / 200);
  const nyq = sfreq / 2;
  // band-stop edges as MNE's _triage_filter_params(reverse=True) computes them
  const sorted = freqs.map((f, i) => ({ f, w: widths[i] })).sort((a, b) => a.f - b.f);
  const freq: number[] = [0];
  const gain: number[] = [1];
  for (const { f, w } of sorted) {
    // notch_filter: lows = f - w/2 - tb/2, highs = f + w/2 + tb/2 are the passband edges;
    // the stop band is [lows + tb/2, highs - tb/2] = [f - w/2, f + w/2]
    const lows = f - w / 2 - tb2;
    const highs = f + w / 2 + tb2;
    freq.push(lows, lows + tb2, highs - tb2, highs);
    gain.push(1, 0, 0, 1);
  }
  if (freq[freq.length - 1] !== nyq) {
    freq.push(nyq);
    gain.push(1);
  }
  const n = autoFilterLength(sfreq, tb2, window);
  const h = firwinDesign(n, freq, gain, window, sfreq);
  return { h, n, lTrans: tb2, hTrans: tb2, lStop: null, hStop: null, lCutoff: null, hCutoff: null, freq, gain };
}

/* ---------------------------------------------------------------- minimum phase */

/**
 * scipy.signal.minimum_phase(h, method='homomorphic', half=False): same length and magnitude
 * response as the linear-phase filter, with its energy at the start (causal). MNE phase='minimum'.
 * n_fft defaults to SciPy's choice, capped at `maxFft` to stay fast in the browser.
 */
export function minimumPhase(h: ArrayLike<number>, maxFft = 1 << 20): Float64Array {
  const n = h.length;
  let nFft = 2 ** Math.ceil(Math.log2((2 * (n - 1)) / 0.01));
  nFft = Math.max(Math.min(nFft, maxFft), nextPow2(n));
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  re.set(h as ArrayLike<number>);
  fft(re, im);
  let minPos = Infinity;
  for (let i = 0; i < nFft; i++) {
    re[i] = Math.hypot(re[i], im[i]);
    im[i] = 0;
    if (re[i] > 0 && re[i] < minPos) minPos = re[i];
  }
  for (let i = 0; i < nFft; i++) re[i] = Math.log(re[i] + 1e-7 * minPos);
  ifft(re, im);
  // cepstral window: 1 at 0, 2 for positive quefrencies, 1 at Nyquist (even n_fft), 0 for negative
  const stop = nFft / 2;
  for (let i = 0; i < nFft; i++) {
    const w = i === 0 ? 1 : i < stop ? 2 : i === stop ? 1 : 0;
    re[i] *= w;
    im[i] = 0;
  }
  fft(re, im);
  // exp of the complex spectrum
  for (let i = 0; i < nFft; i++) {
    const m = Math.exp(re[i]);
    const a = im[i];
    re[i] = m * Math.cos(a);
    im[i] = m * Math.sin(a);
  }
  ifft(re, im);
  return re.slice(0, n);
}

/* ---------------------------------------------------------------- Butterworth (SOS) */

/** A second-order section [b0, b1, b2, a0, a1, a2] with a0 = 1. */
export type Section = [number, number, number, number, number, number];

interface Cx {
  re: number;
  im: number;
}
const cmul = (a: Cx, b: Cx): Cx => ({ re: a.re * b.re - a.im * b.im, im: a.re * b.im + a.im * b.re });
const cdiv = (a: Cx, b: Cx): Cx => {
  const d = b.re * b.re + b.im * b.im;
  return { re: (a.re * b.re + a.im * b.im) / d, im: (a.im * b.re - a.re * b.im) / d };
};

/**
 * scipy.signal.butter(order, wn, btype, output='sos') for 'lowpass' or 'highpass'; wn relative to
 * Nyquist (0–1). The pairing of poles into sections may differ from SciPy's, the response does not.
 */
export function butterSos(order: number, wn: number, btype: 'lowpass' | 'highpass'): Section[] {
  // analog prototype poles (buttap), unit cutoff
  const proto: Cx[] = [];
  for (let m = -order + 1; m < order; m += 2) {
    const a = (Math.PI * m) / (2 * order);
    proto.push({ re: -Math.cos(a), im: -Math.sin(a) });
  }
  const fs = 2;
  const warped = 2 * fs * Math.tan((Math.PI * wn) / fs);
  const fs2 = 2 * fs;
  // analog transform
  let poles: Cx[];
  let k = 1;
  if (btype === 'lowpass') {
    poles = proto.map((p) => ({ re: p.re * warped, im: p.im * warped }));
    k = warped ** order;
  } else {
    poles = proto.map((p) => cdiv({ re: warped, im: 0 }, p));
    // k * real(prod(-z) / prod(-p)) with z = []: prod(-p_proto) = 1 for Butterworth
    let prod: Cx = { re: 1, im: 0 };
    for (const p of proto) prod = cmul(prod, { re: -p.re, im: -p.im });
    k = 1 / prod.re;
  }
  // bilinear transform
  const zPoles = poles.map((p) => cdiv({ re: fs2 + p.re, im: p.im }, { re: fs2 - p.re, im: -p.im }));
  let num: Cx = { re: 1, im: 0 };
  let den: Cx = { re: 1, im: 0 };
  if (btype === 'highpass') for (let i = 0; i < order; i++) num = cmul(num, { re: fs2, im: 0 }); // fs2 - 0 per analog zero at 0
  for (const p of poles) den = cmul(den, { re: fs2 - p.re, im: -p.im });
  const kz = k * cdiv(num, den).re;
  // digital zeros: at z = -1 (low-pass) or z = +1 (high-pass)
  const zr = btype === 'lowpass' ? -1 : 1;
  // pair poles: conjugate pairs (im > 0), then a lone real pole
  const pairs = zPoles.filter((p) => p.im > 1e-14).sort((a, b) => Math.hypot(a.re, a.im) - Math.hypot(b.re, b.im));
  const reals = zPoles.filter((p) => Math.abs(p.im) <= 1e-14);
  const sos: Section[] = [];
  for (const r of reals) sos.push([1, -zr, 0, 1, -r.re, 0]);
  for (const p of pairs) sos.push([1, -2 * zr, 1, 1, -2 * p.re, p.re * p.re + p.im * p.im]);
  // put the gain on the first section
  sos[0] = [sos[0][0] * kz, sos[0][1] * kz, sos[0][2] * kz, sos[0][3], sos[0][4], sos[0][5]];
  return sos;
}

/** scipy.signal.sosfilt with optional initial conditions zi ([section][2]). */
export function sosfilt(sos: Section[], x: ArrayLike<number>, zi?: number[][]): Float64Array {
  let y = Float64Array.from(x as ArrayLike<number>);
  sos.forEach((s, si) => {
    const [b0, b1, b2, , a1, a2] = s;
    let z1 = zi ? zi[si][0] : 0;
    let z2 = zi ? zi[si][1] : 0;
    const out = new Float64Array(y.length);
    for (let i = 0; i < y.length; i++) {
      const xi = y[i];
      const yi = b0 * xi + z1;
      z1 = b1 * xi - a1 * yi + z2;
      z2 = b2 * xi - a2 * yi;
      out[i] = yi;
    }
    y = out;
  });
  return y;
}

/** scipy.signal.sosfilt_zi: steady-state initial conditions for a unit step. */
export function sosfiltZi(sos: Section[]): number[][] {
  let scale = 1;
  return sos.map(([b0, b1, b2, , a1, a2]) => {
    // lfilter_zi for a biquad: (I - A) zi = B, with A the companion matrix transposed
    const B1 = b1 - a1 * b0;
    const B2 = b2 - a2 * b0;
    // I - A = [[1 + a1, -1], [a2, 1]]
    const det = (1 + a1) * 1 + a2;
    const z0 = (B1 * 1 + B2) / det;
    const z1 = ((1 + a1) * B2 - a2 * B1) / det;
    const out = [z0 * scale, z1 * scale];
    scale *= (b0 + b1 + b2) / (1 + a1 + a2);
    return out;
  });
}

/** scipy.signal.sosfiltfilt(sos, x, padlen=0): forward-backward filtering, zero phase. */
export function sosfiltfiltNoPad(sos: Section[], x: ArrayLike<number>): Float64Array {
  const zi = sosfiltZi(sos);
  const x0 = (x as ArrayLike<number>)[0];
  const fwd = sosfilt(sos, x, zi.map((z) => [z[0] * x0, z[1] * x0]));
  fwd.reverse();
  const y0 = fwd[0];
  const back = sosfilt(sos, fwd, zi.map((z) => [z[0] * y0, z[1] * y0]));
  return back.reverse();
}

/** mne.filter.estimate_ringing_samples for an SOS filter (used as the IIR padding length). */
export function estimateRingingSamples(sos: Section[], maxTry = 100000): number {
  const nPer = 1000;
  let zi = sos.map(() => [0, 0]);
  let lastGood = nPer;
  let thresh = 0;
  const nChunks = Math.ceil(maxTry / nPer);
  for (let ii = 0; ii < nChunks; ii++) {
    const x = new Float64Array(nPer);
    if (ii === 0) x[0] = 1;
    // run with state
    const h = new Float64Array(nPer);
    const state = zi.map((z) => [...z]);
    for (let i = 0; i < nPer; i++) {
      let v = x[i];
      sos.forEach(([b0, b1, b2, , a1, a2], si) => {
        const yi = b0 * v + state[si][0];
        state[si][0] = b1 * v - a1 * yi + state[si][1];
        state[si][1] = b2 * v - a2 * yi;
        v = yi;
      });
      h[i] = Math.abs(v);
    }
    zi = state;
    let mx = 0;
    for (const v of h) if (v > mx) mx = v;
    thresh = Math.max(0.001 * mx, thresh);
    let idx = -1;
    for (let i = nPer - 1; i >= 0; i--)
      if (h[i] > thresh) {
        idx = i;
        break;
      }
    if (idx >= 0) lastGood = idx;
    else return (ii - 1) * nPer + lastGood;
  }
  return maxTry;
}

/* ---------------------------------------------------------------- application */

/** MNE's 'reflect_limited' padding: odd reflection up to the signal length, zeros beyond. */
export function reflectLimitedPad(x: ArrayLike<number>, nPad: number): Float64Array {
  const n = x.length;
  const zl = Math.max(nPad - n + 1, 0);
  const nr = Math.min(nPad, n - 1); // reflected samples available
  const out = new Float64Array(n + 2 * nPad);
  const x0 = x[0];
  const xe = x[n - 1];
  // left: zeros, then 2*x0 - x[nPad..1]
  let o = zl;
  for (let k = nr; k >= 1; k--) out[o++] = 2 * x0 - x[k];
  for (let i = 0; i < n; i++) out[o++] = x[i];
  for (let k = 1; k <= nr; k++) out[o++] = 2 * xe - x[n - 1 - k];
  return out;
}

/** Linear convolution via FFT, full length. */
export function fftConvolve(a: ArrayLike<number>, b: ArrayLike<number>): Float64Array {
  const nOut = a.length + b.length - 1;
  const nFft = nextPow2(nOut);
  const ar = new Float64Array(nFft);
  const ai = new Float64Array(nFft);
  const br = new Float64Array(nFft);
  const bi = new Float64Array(nFft);
  ar.set(a as ArrayLike<number>);
  br.set(b as ArrayLike<number>);
  fft(ar, ai);
  fft(br, bi);
  for (let i = 0; i < nFft; i++) {
    const r = ar[i] * br[i] - ai[i] * bi[i];
    const im = ar[i] * bi[i] + ai[i] * br[i];
    ar[i] = r;
    ai[i] = im;
  }
  ifft(ar, ai);
  return ar.slice(0, nOut);
}

/**
 * Apply an FIR filter as MNE does (overlap-add with 'reflect_limited' padding).
 * phase 'zero': symmetric filter, output shifted by (n-1)/2 (non-causal, no delay);
 * 'minimum' or 'linear': output not shifted (causal; a linear-phase filter then delays by (n-1)/2).
 */
export function firFilter(h: ArrayLike<number>, x: ArrayLike<number>, phase: 'zero' | 'minimum' | 'linear' = 'zero', pad = true): Float64Array {
  const nh = h.length;
  const nx = x.length;
  const nEdge = pad ? Math.max(Math.min(nh, nx) - 1, 0) : 0;
  const xe = nEdge ? reflectLimitedPad(x, nEdge) : Float64Array.from(x as ArrayLike<number>);
  const full = fftConvolve(xe, h);
  const shift = (phase === 'zero' ? (nh - 1) / 2 : 0) + nEdge;
  return full.slice(shift, shift + nx);
}

/** Apply an IIR filter as MNE does: 'zero' = sosfiltfilt with reflect_limited padding; 'forward' = causal sosfilt. */
export function iirFilter(sos: Section[], x: ArrayLike<number>, phase: 'zero' | 'forward' = 'zero', padlen?: number): Float64Array {
  if (phase === 'forward') return sosfilt(sos, x);
  const p = Math.min(padlen ?? estimateRingingSamples(sos), x.length - 1);
  const xe = p ? reflectLimitedPad(x, p) : Float64Array.from(x as ArrayLike<number>);
  const y = sosfiltfiltNoPad(sos, xe);
  return y.slice(p, p + x.length);
}

/* ---------------------------------------------------------------- responses */

export interface Response {
  freqs: number[];
  /** Magnitude (linear). */
  mag: number[];
  /** Phase (radians, unwrapped). */
  phase: number[];
}

function unwrap(p: number[]): number[] {
  const out = p.slice();
  for (let i = 1; i < out.length; i++) {
    let d = out[i] - out[i - 1];
    while (d > Math.PI) {
      out[i] -= 2 * Math.PI;
      d -= 2 * Math.PI;
    }
    while (d < -Math.PI) {
      out[i] += 2 * Math.PI;
      d += 2 * Math.PI;
    }
  }
  return out;
}

/** Frequency response of an FIR filter at the given frequencies (Hz), by direct evaluation. */
export function firResponse(h: ArrayLike<number>, freqs: number[], sfreq: number): Response {
  const mag: number[] = [];
  const ph: number[] = [];
  for (const f of freqs) {
    const w = (2 * Math.PI * f) / sfreq;
    // rotate a phasor instead of calling cos/sin for every tap; re-anchor every 1024 taps
    const cw = Math.cos(w);
    const sw = Math.sin(w);
    let re = 0;
    let im = 0;
    let c = 1;
    let s = 0;
    for (let k = 0; k < h.length; k++) {
      if ((k & 1023) === 0) {
        c = Math.cos(w * k);
        s = Math.sin(w * k);
      }
      re += h[k] * c;
      im -= h[k] * s;
      const c2 = c * cw - s * sw;
      s = s * cw + c * sw;
      c = c2;
    }
    mag.push(Math.hypot(re, im));
    ph.push(Math.atan2(im, re));
  }
  return { freqs, mag, phase: unwrap(ph) };
}

/** Frequency response of an FIR filter on a uniform grid 0..Nyquist via FFT (fast for long filters). */
export function firResponseFft(h: ArrayLike<number>, sfreq: number, nFreqs = 4096): Response {
  const nFft = Math.max(nextPow2(h.length), nextPow2(2 * nFreqs));
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  re.set(h as ArrayLike<number>);
  fft(re, im);
  const freqs: number[] = [];
  const mag: number[] = [];
  const ph: number[] = [];
  for (let i = 0; i <= nFft / 2; i++) {
    freqs.push((i * sfreq) / nFft);
    mag.push(Math.hypot(re[i], im[i]));
    ph.push(Math.atan2(im[i], re[i]));
  }
  return { freqs, mag, phase: unwrap(ph) };
}

/** Frequency response of a cascade of second-order sections. */
export function sosResponse(sos: Section[], freqs: number[], sfreq: number): Response {
  const mag: number[] = [];
  const ph: number[] = [];
  for (const f of freqs) {
    const w = (2 * Math.PI * f) / sfreq;
    const z1: Cx = { re: Math.cos(w), im: -Math.sin(w) };
    const z2: Cx = { re: Math.cos(2 * w), im: -Math.sin(2 * w) };
    let H: Cx = { re: 1, im: 0 };
    for (const [b0, b1, b2, a0, a1, a2] of sos) {
      const num: Cx = { re: b0 + b1 * z1.re + b2 * z2.re, im: b1 * z1.im + b2 * z2.im };
      const den: Cx = { re: a0 + a1 * z1.re + a2 * z2.re, im: a1 * z1.im + a2 * z2.im };
      H = cmul(H, cdiv(num, den));
    }
    mag.push(Math.hypot(H.re, H.im));
    ph.push(Math.atan2(H.im, H.re));
  }
  return { freqs, mag, phase: unwrap(ph) };
}

/** Group delay (s) from an unwrapped phase response, by finite differences. */
export function groupDelay(r: Response): number[] {
  const n = r.freqs.length;
  return r.freqs.map((_, i) => {
    const a = Math.max(0, i - 1);
    const b = Math.min(n - 1, i + 1);
    const df = r.freqs[b] - r.freqs[a];
    return df > 0 ? -(r.phase[b] - r.phase[a]) / (2 * Math.PI * df) : 0;
  });
}

/** Impulse response of an SOS cascade (n samples). */
export function sosImpulse(sos: Section[], n: number): Float64Array {
  const x = new Float64Array(n);
  x[0] = 1;
  return sosfilt(sos, x);
}

/** 20·log10 with a floor. */
export function db(v: number, floor = -200): number {
  return v > 0 ? Math.max(20 * Math.log10(v), floor) : floor;
}
