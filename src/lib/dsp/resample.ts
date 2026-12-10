/**
 * Resampling, as MNE-Python does it (mne.filter.resample, Raw/Epochs.resample):
 * - method "fft": scipy.signal.resample adapted by MNE (edge padding, then truncating or zero-padding the
 *   spectrum: an ideal "brick-wall" low-pass at the new Nyquist frequency);
 * - method "polyphase": scipy.signal.resample_poly (upsample by `up`, Kaiser-windowed sinc low-pass,
 *   keep every `down`-th sample).
 * Plus plain decimation (keeping every k-th sample, no filter), which is what `decim=` does.
 * Tested against MNE/SciPy in __tests__/resample.test.ts.
 */
import { dft } from './spectrum';

/* ---------- Kaiser-windowed FIR design (scipy.signal.firwin) ---------- */

/** Modified Bessel function of the first kind, order 0 (power series). */
export function besselI0(x: number): number {
  let sum = 1;
  let term = 1;
  const q = (x * x) / 4;
  for (let k = 1; k < 200; k++) {
    term *= q / (k * k);
    sum += term;
    if (term < sum * 1e-17) break;
  }
  return sum;
}

/** Kaiser window of length n (symmetric, as scipy.signal.get_window(('kaiser', beta), n, fftbins=False)). */
export function kaiser(n: number, beta: number): Float64Array {
  const w = new Float64Array(n);
  if (n === 1) {
    w[0] = 1;
    return w;
  }
  const denom = besselI0(beta);
  for (let i = 0; i < n; i++) {
    const r = (2 * i) / (n - 1) - 1;
    w[i] = besselI0(beta * Math.sqrt(Math.max(0, 1 - r * r))) / denom;
  }
  return w;
}

const sinc = (x: number) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));

/**
 * Linear-phase low-pass FIR filter with `numtaps` taps and cutoff `cutoff` (fraction of the Nyquist
 * frequency, 0–1), Kaiser window with parameter `beta`, scaled to unit gain at 0 Hz: scipy.signal.firwin.
 */
export function firwinKaiser(numtaps: number, cutoff: number, beta: number): Float64Array {
  const alpha = (numtaps - 1) / 2;
  const w = kaiser(numtaps, beta);
  const h = new Float64Array(numtaps);
  let s = 0;
  for (let i = 0; i < numtaps; i++) {
    h[i] = cutoff * sinc(cutoff * (i - alpha)) * w[i];
    s += h[i];
  }
  for (let i = 0; i < numtaps; i++) h[i] /= s;
  return h;
}

/** Python's round(): halves go to the nearest even integer (MNE's lengths depend on it). */
export function roundHalfEven(v: number): number {
  const r = Math.round(v);
  return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));

/** Reduce up/down to lowest terms. */
export function reduceRatio(up: number, down: number): [number, number] {
  const g = gcd(up, down);
  return [up / g, down / g];
}

/**
 * The anti-aliasing filter resample_poly designs for up/down (both reduced): cutoff 1/max(up, down) of
 * the Nyquist frequency of the upsampled signal, half-length `halfLenFactor`·max(up, down) taps,
 * Kaiser window (SciPy and MNE defaults: beta 5, factor 10). `cutoffScale` < 1 moves the cutoff down.
 */
export function polyphaseFilter(up: number, down: number, opts: { beta?: number; halfLenFactor?: number; cutoffScale?: number } = {}): Float64Array {
  const { beta = 5, halfLenFactor = 10, cutoffScale = 1 } = opts;
  const maxRate = Math.max(up, down);
  const halfLen = Math.max(1, Math.round(halfLenFactor * maxRate));
  return firwinKaiser(2 * halfLen + 1, cutoffScale / maxRate, beta);
}

/* ---------- Signal extension (numpy.pad modes used by MNE and scipy.signal.upfirdn) ---------- */

export type PadMode = 'constant' | 'edge' | 'reflect';

/** Value of x at index i (possibly outside 0…n−1) under a numpy.pad-style extension. */
function extended(x: ArrayLike<number>, i: number, mode: PadMode): number {
  const n = x.length;
  if (i >= 0 && i < n) return x[i];
  if (mode === 'constant') return 0;
  if (mode === 'edge') return x[i < 0 ? 0 : n - 1];
  // 'reflect' (numpy, reflect_type 'even'): d c b | a b c d | c b a, period 2(n − 1)
  if (n === 1) return x[0];
  const p = 2 * (n - 1);
  let j = ((i % p) + p) % p;
  if (j >= n) j = p - j;
  return x[j];
}

/**
 * scipy.signal.upfirdn: upsample by `up` (insert zeros), filter with h, keep every `down`-th sample.
 * Output length ((n − 1)·up + len(h) − 1) // down + 1; samples outside x follow `mode`.
 */
export function upfirdn(h: ArrayLike<number>, x: ArrayLike<number>, up: number, down: number, mode: PadMode = 'constant'): Float64Array {
  const n = x.length;
  const nh = h.length;
  const outLen = Math.floor(((n - 1) * up + nh - 1) / down) + 1;
  const y = new Float64Array(outLen);
  for (let m = 0; m < outLen; m++) {
    const t = m * down; // index in the upsampled, filtered signal
    // y[t] = sum_k h[k] xu[t − k], xu[j] = x[j/up] when j % up === 0
    let s = 0;
    // k ≡ t (mod up) so that t − k is a multiple of up
    for (let k = t % up; k < nh; k += up) {
      const j = (t - k) / up;
      s += h[k] * (mode === 'constant' && (j < 0 || j >= n) ? 0 : extended(x, j, mode));
    }
    y[m] = s;
  }
  return y;
}

/**
 * scipy.signal.resample_poly(x, up, down, window=h or ('kaiser', beta), padtype=mode). `filter` overrides the
 * designed filter (unit DC gain; it is multiplied by `up` here, as SciPy does). Output length ceil(n·up/down).
 */
export function resamplePoly(x: ArrayLike<number>, up0: number, down0: number, opts: { filter?: Float64Array; mode?: PadMode; beta?: number } = {}): Float64Array {
  const [up, down] = reduceRatio(up0, down0);
  const n = x.length;
  if (up === 1 && down === 1) return Float64Array.from(x);
  const nOut = Math.floor((n * up) / down) + ((n * up) % down ? 1 : 0);
  const h0 = opts.filter ?? polyphaseFilter(up, down, { beta: opts.beta });
  const halfLen = Math.floor((h0.length - 1) / 2);
  const nPrePad = down - (halfLen % down);
  const nPreRemove = Math.floor((halfLen + nPrePad) / down);
  const outputLen = (lenH: number) => Math.floor(((n - 1) * up + lenH - 1) / down) + 1;
  let nPostPad = 0;
  while (outputLen(h0.length + nPrePad + nPostPad) < nOut + nPreRemove) nPostPad++;
  const h = new Float64Array(nPrePad + h0.length + nPostPad);
  for (let i = 0; i < h0.length; i++) h[nPrePad + i] = h0[i] * up;
  const y = upfirdn(h, x, up, down, opts.mode ?? 'constant');
  return y.slice(nPreRemove, nPreRemove + nOut);
}

/* ---------- FFT resampling (MNE's adaptation of scipy.signal.resample) ---------- */

/** Real FFT of x: bins 0 … floor(n/2) as [re, im]. */
function rfft(x: ArrayLike<number>): { re: Float64Array; im: Float64Array } {
  const n = x.length;
  const re = Float64Array.from(x);
  const im = new Float64Array(n);
  dft(re, im);
  const m = Math.floor(n / 2) + 1;
  return { re: re.slice(0, m), im: im.slice(0, m) };
}

/** Inverse of rfft for an output of length n (missing bins are zero; like numpy.fft.irfft). */
function irfft(re: Float64Array, im: Float64Array, n: number): Float64Array {
  const fr = new Float64Array(n);
  const fi = new Float64Array(n);
  const half = Math.floor(n / 2);
  for (let k = 0; k <= half && k < re.length; k++) {
    fr[k] = re[k];
    fi[k] = k === 0 || (n % 2 === 0 && k === half) ? 0 : im[k];
  }
  for (let k = 1; k < n - half; k++) {
    fr[n - k] = fr[k];
    fi[n - k] = -fi[k];
  }
  // inverse DFT via the forward one: conj(DFT(conj(X))) / n
  for (let k = 0; k < n; k++) fi[k] = -fi[k];
  dft(fr, fi);
  const y = new Float64Array(n);
  for (let k = 0; k < n; k++) y[k] = fr[k] / n;
  return y;
}

/** MNE's edge padding before FFT resampling: 'reflect_limited' (Raw) or 'edge' (Epochs, Evoked). */
function smartPad(x: ArrayLike<number>, n0: number, n1: number, mode: 'reflect_limited' | 'edge'): Float64Array {
  const n = x.length;
  const out = new Float64Array(n0 + n + n1);
  if (mode === 'edge') {
    for (let i = 0; i < n0; i++) out[i] = x[0];
    for (let i = 0; i < n1; i++) out[n0 + n + i] = x[n - 1];
  } else {
    // 2·x[0] − x[n0 … 1] (zeros beyond the data), and 2·x[−1] − x[−2 … −n1−1]
    const lz = Math.max(n0 - n + 1, 0);
    const lr = n0 - lz;
    for (let i = 0; i < lr; i++) out[lz + i] = 2 * x[0] - x[lr - i];
    const rz = Math.max(n1 - n + 1, 0);
    const rr = n1 - rz;
    for (let i = 0; i < rr; i++) out[n0 + n + i] = 2 * x[n - 1] - x[n - 2 - i];
  }
  for (let i = 0; i < n; i++) out[n0 + i] = x[i];
  return out;
}

/**
 * mne.filter.resample(x, up, down, method="fft", npad, pad): pad the edges, take the FFT, keep the bins
 * below the new Nyquist frequency (or add zeros above the old one), inverse FFT, remove the padding.
 * Raw.resample uses npad "auto" and pad "reflect_limited"; Epochs/Evoked.resample use pad "edge".
 */
export function resampleFFT(x: ArrayLike<number>, up: number, down: number, opts: { npad?: 'auto' | number; pad?: 'reflect_limited' | 'edge' } = {}): Float64Array {
  const n = x.length;
  const ratio = up / down;
  const finalLen = Math.max(roundHalfEven(ratio * n), 1);
  let npads: [number, number];
  if ((opts.npad ?? 'auto') === 'auto') {
    const minAdd = Math.min(Math.floor(n / 8), 100) * 2;
    const total = 2 ** Math.ceil(Math.log2(n + minAdd)) - n;
    const half = Math.floor(total / 2);
    npads = [half, half + (total % 2)];
  } else npads = [opts.npad as number, opts.npad as number];
  const xp = smartPad(x, npads[0], npads[1], opts.pad ?? 'reflect_limited');
  const origLen = xp.length;
  const newLen = Math.max(roundHalfEven(ratio * origLen), 1);
  const rem0 = roundHalfEven(ratio * npads[0]);
  const rem1 = newLen - finalLen - rem0;
  const { re, im } = rfft(xp);
  const shorter = newLen < origLen;
  const useLen = shorter ? newLen : origLen;
  if (useLen % 2 === 0) {
    const nyq = useLen / 2;
    if (nyq < re.length) {
      const g = shorter ? 2 : 0.5;
      re[nyq] *= g;
      im[nyq] *= g;
    }
  }
  const scale = newLen / origLen;
  for (let k = 0; k < re.length; k++) {
    re[k] *= scale;
    im[k] *= scale;
  }
  const y = irfft(re, im, newLen);
  return y.slice(rem0, newLen - rem1);
}

/** Keep every k-th sample, starting with the first: decim= in mne.Epochs, epochs.decimate() (no filter). */
export function decimate(x: ArrayLike<number>, k: number, offset = 0): Float64Array {
  const out = new Float64Array(Math.ceil((x.length - offset) / k));
  for (let i = 0; i < out.length; i++) out[i] = x[offset + i * k];
  return out;
}

/** Gain (linear) of an FIR filter h, sampled at fs, at frequency f. */
export function firGain(h: ArrayLike<number>, fs: number, f: number): number {
  let re = 0;
  let im = 0;
  const w = (2 * Math.PI * f) / fs;
  for (let k = 0; k < h.length; k++) {
    re += h[k] * Math.cos(w * k);
    im -= h[k] * Math.sin(w * k);
  }
  return Math.hypot(re, im);
}
