/**
 * Time-frequency decomposition as convolution with complex kernels.
 *
 * Short-time Fourier transform, Morlet wavelets, filter-Hilbert and multitapers all compute
 * the same thing: the signal convolved with a windowed complex oscillation (Bruns, 2004).
 * They differ only in the window's shape and how its length changes with frequency, and
 * multitapers average the power of several orthogonal windows. This module builds each
 * kernel and runs any of them through one convolution engine.
 */
import { dpss } from './dpss';
import { fft, ifft, nextPow2, padded } from './fft';
import { morlet, type WaveletNorm } from './morlet';
import { analyticFFT } from './simulate';

export interface Kernel {
  re: Float64Array;
  im: Float64Array;
}

/** One frequency's kernel(s): power = scale · Σk wk²|ck|² / Σk wk² (MNE's multitaper weighting). */
export interface KernelSet {
  freq: number;
  kernels: Kernel[];
  weights: number[];
  scale: number;
  /**
   * 'fft': filter with the real part only, then take the analytic signal of each filtered trial with
   * an FFT (as `mne.filter` + `apply_hilbert` does). The complex kernel stays for display and resolution.
   */
  analytic?: 'fft';
}

export type TFMethod = 'stft' | 'morlet' | 'hilbert' | 'multitaper';

const single = (freq: number, k: Kernel): KernelSet => ({ freq, kernels: [k], weights: [1], scale: 1 });

/** Scale a complex kernel so a unit-amplitude sinusoid at `freq` gives |output| = 1. */
function amplitudeNormalize(k: Kernel, sfreq: number, freq: number): Kernel {
  const L = k.re.length;
  const c = (L - 1) / 2;
  let sr = 0;
  let si = 0;
  for (let n = 0; n < L; n++) {
    const ph = (-2 * Math.PI * freq * (n - c)) / sfreq;
    const cr = Math.cos(ph);
    const ci = Math.sin(ph);
    sr += k.re[n] * cr - k.im[n] * ci;
    si += k.re[n] * ci + k.im[n] * cr;
  }
  const s = 2 / (Math.hypot(sr, si) || 1);
  return { re: k.re.map((v) => v * s), im: k.im.map((v) => v * s) };
}

function oddLength(seconds: number, sfreq: number): number {
  const n = Math.max(3, Math.round(seconds * sfreq));
  return n % 2 ? n : n + 1;
}

/* ---------- Short-time Fourier transform ---------- */

export type STFTWindow = 'hann' | 'rect' | 'gaussian';

/** A window of fixed duration (the same at every frequency) times a complex exponential. */
export function stftKernel(sfreq: number, freq: number, winSec: number, window: STFTWindow = 'hann'): KernelSet {
  const L = oddLength(winSec, sfreq);
  const c = (L - 1) / 2;
  const re = new Float64Array(L);
  const im = new Float64Array(L);
  for (let n = 0; n < L; n++) {
    const w =
      window === 'rect' ? 1
      : window === 'hann' ? Math.sin((Math.PI * (n + 1)) / (L + 1)) ** 2
      : Math.exp(-0.5 * ((n - c) / (L / 6)) ** 2);
    const ph = (2 * Math.PI * freq * (n - c)) / sfreq;
    re[n] = w * Math.cos(ph);
    im[n] = w * Math.sin(ph);
  }
  return single(freq, amplitudeNormalize({ re, im }, sfreq, freq));
}

/* ---------- Morlet wavelets ---------- */

/** zeroMean defaults to true, as Epochs.compute_tfr("morlet") and tfr_array_morlet in MNE ≥ 1.8. */
export function morletKernel(sfreq: number, freq: number, nCycles: number, norm: WaveletNorm = 'amplitude', zeroMean = true): KernelSet {
  const w = morlet(sfreq, freq, nCycles, norm, zeroMean);
  return single(freq, { re: w.re, im: w.im });
}

/* ---------- Band-pass filter + Hilbert transform ---------- */

export interface HilbertDesign {
  /** Pass band edges (Hz). */
  lFreq: number;
  hFreq: number;
  /** Transition band widths (Hz); the −6 dB points sit in their middle, as in MNE's FIR design. */
  lTrans: number;
  hTrans: number;
  /** Filter length (samples), 3.3 / min(transition) seconds as for MNE's Hamming FIR. */
  length: number;
}

/**
 * Pass band of width `bandwidth` centred on `freq`, with transition bands of half that width
 * (at least 1 Hz) on each side.
 */
export function hilbertDesign(sfreq: number, freq: number, bandwidth: number): HilbertDesign {
  // A lower edge below 1 Hz would need a very long filter: use a low-pass instead (as the MNE code does).
  // Snapped to 1e-9 Hz: log-spaced grids give e.g. 3 Hz as 2.9999999999999996 in one JavaScript
  // engine and 3.0000000000000004 in another, which put the lower edge of a 4 Hz band on either side
  // of the 1 Hz rule below (server and browser then drew different kernels).
  const lo = Math.round((freq - bandwidth / 2) * 1e9) / 1e9;
  const lFreq = lo < 1 ? 0 : lo;
  const hFreq = Math.min(sfreq / 2 - 1, freq + bandwidth / 2);
  const t = Math.max(1, bandwidth / 2);
  const lTrans = Math.min(t, lFreq);
  const hTrans = Math.min(t, sfreq / 2 - hFreq);
  const minTrans = lFreq > 0 ? Math.min(lTrans, hTrans) : hTrans;
  // Every transition is at least 1 Hz wide, so the filter is at most 3.3 s long.
  // MNE converts the length to samples rounding up ("3.3 / trans s").
  const n = Math.ceil((3.3 / minTrans) * sfreq - 1e-9);
  return { lFreq, hFreq, lTrans, hTrans, length: n % 2 ? n : n + 1 };
}

/**
 * Analytic band-pass kernel h + i·H{h}, built as MNE's firwin design builds h: a Hamming-windowed
 * low-pass at the upper cutoff minus one at the lower cutoff, each with the length its own
 * transition band needs (3.3 / transition s), centred and scaled to unit gain at DC.
 * For power, tfrKernels filters with h and takes the FFT analytic signal (as apply_hilbert does).
 */
export function hilbertKernel(sfreq: number, freq: number, bandwidth: number): KernelSet {
  const des = hilbertDesign(sfreq, freq, bandwidth);
  const L = des.length;
  const re = new Float64Array(L);
  const im = new Float64Array(L);
  const pieces: [number, number, number][] = [[des.hTrans, des.hFreq + des.hTrans / 2, 1]];
  if (des.lFreq > 0) pieces.push([des.lTrans, des.lFreq - des.lTrans / 2, -1]);
  for (const [trans, cutoff, sign] of pieces) {
    let n = Math.round((3.3 / trans) * sfreq);
    n += 1 - (n % 2);
    const c = (n - 1) / 2;
    const pr = new Float64Array(n);
    const pi = new Float64Array(n);
    let sum = 0;
    for (let k = 0; k < n; k++) {
      const w = n > 1 ? 0.54 - 0.46 * Math.cos((2 * Math.PI * k) / (n - 1)) : 1;
      const t = (k - c) / sfreq;
      pr[k] = k === c ? w * 2 * cutoff : (w * Math.sin(2 * Math.PI * cutoff * t)) / (Math.PI * t);
      pi[k] = k === c ? 0 : (w * (1 - Math.cos(2 * Math.PI * cutoff * t))) / (Math.PI * t);
      sum += pr[k];
    }
    const off = (L - n) / 2;
    for (let k = 0; k < n; k++) {
      re[off + k] += (sign * pr[k]) / sum;
      im[off + k] += (sign * pi[k]) / sum;
    }
  }
  return { ...single(freq, amplitudeNormalize({ re, im }, sfreq, freq)), analytic: 'fft' };
}

/* ---------- Multitapers ---------- */

export interface MultitaperInfo {
  /** Window duration (s). */
  tWin: number;
  /** Number of tapers kept. */
  nTapers: number;
  /** Half-width of the frequency smoothing, ± (Hz): time_bandwidth / (2·tWin). */
  halfBandwidth: number;
}

export function multitaperInfo(freq: number, nCycles: number, timeBandwidth: number): MultitaperInfo {
  const tWin = nCycles / freq;
  return { tWin, nTapers: Math.max(1, Math.floor(timeBandwidth - 1)), halfBandwidth: timeBandwidth / (2 * tWin) };
}

/**
 * DPSS-tapered complex exponentials, exactly as mne.time_frequency.tfr_array_multitaper builds them
 * (window = nCycles / freq seconds, floor(time_bandwidth − 1) tapers, zero mean, MNE normalization).
 */
export function multitaperKernels(sfreq: number, freq: number, nCycles: number, timeBandwidth = 4, zeroMean = true): KernelSet {
  const tWin = nCycles / freq;
  let M = 0;
  while (M / sfreq < tWin) M++;
  const K = Math.max(1, Math.floor(timeBandwidth - 1));
  const { tapers, ratios } = dpss(M, timeBandwidth / 2, K, false);
  // Keep low-bias tapers (concentration > 0.9), or the best one.
  let keep = tapers.map((_, k) => k).filter((k) => ratios[k] > 0.9);
  if (keep.length === 0) keep = [ratios.indexOf(Math.max(...ratios))];
  const kernels = keep.map((k) => {
    const re = new Float64Array(M);
    const im = new Float64Array(M);
    for (let n = 0; n < M; n++) {
      const ph = 2 * Math.PI * freq * (n / sfreq - tWin / 2);
      re[n] = Math.cos(ph) * tapers[k][n];
      im[n] = Math.sin(ph) * tapers[k][n];
    }
    if (zeroMean) {
      let mr = 0;
      let mi = 0;
      for (let n = 0; n < M; n++) {
        mr += re[n];
        mi += im[n];
      }
      for (let n = 0; n < M; n++) {
        re[n] -= mr / M;
        im[n] -= mi / M;
      }
    }
    let e = 0;
    for (let n = 0; n < M; n++) e += re[n] * re[n] + im[n] * im[n];
    const s = 1 / (Math.sqrt(0.5) * Math.sqrt(e));
    for (let n = 0; n < M; n++) {
      re[n] *= s;
      im[n] *= s;
    }
    return { re, im };
  });
  return { freq, kernels, weights: keep.map((k) => Math.sqrt(ratios[k])), scale: 2 };
}

/* ---------- Convolution engine ---------- */

export interface KernelTFROptions {
  /** Inter-trial phase coherence (single-kernel sets only). */
  itc?: boolean;
  /** 'zero' (MNE) or 'reflect' (mirror the data at both edges). */
  pad?: 'zero' | 'reflect';
}

export interface KernelTFRResult {
  /** power[f][t], averaged over trials. */
  power: Float64Array[];
  itc?: Float64Array[];
}

/** Convolve every trial with every kernel ("same" mode, as MNE) and average power over trials. */
export function tfrKernels(trials: ArrayLike<number>[], bank: KernelSet[], opts: KernelTFROptions = {}): KernelTFRResult {
  if (opts.pad === 'reflect') return tfrKernelsReflect(trials, bank, opts);
  const nTimes = trials[0].length;
  const maxLen = Math.max(...bank.flatMap((s) => s.kernels.map((k) => k.re.length)));
  const nfft = nextPow2(nTimes + maxLen - 1);
  const kFft = bank.map((s) =>
    s.kernels.map((k) => {
      const p = s.analytic === 'fft' ? padded(nfft, k.re) : padded(nfft, k.re, k.im);
      fft(p.re, p.im);
      return p;
    }),
  );
  const wNorm = bank.map((s) => s.weights.reduce((a, w) => a + w * w, 0));
  const power = bank.map(() => new Float64Array(nTimes));
  const itcRe = opts.itc ? bank.map(() => new Float64Array(nTimes)) : undefined;
  const itcIm = opts.itc ? bank.map(() => new Float64Array(nTimes)) : undefined;
  const bufRe = new Float64Array(nfft);
  const bufIm = new Float64Array(nfft);

  for (const x of trials) {
    const X = padded(nfft, x);
    fft(X.re, X.im);
    bank.forEach((set, fi) => {
      const p = power[fi];
      const g = set.scale / wNorm[fi];
      set.kernels.forEach((k, ki) => {
        const W = kFft[fi][ki];
        for (let i = 0; i < nfft; i++) {
          bufRe[i] = X.re[i] * W.re[i] - X.im[i] * W.im[i];
          bufIm[i] = X.re[i] * W.im[i] + X.im[i] * W.re[i];
        }
        ifft(bufRe, bufIm);
        const start = Math.floor((k.re.length - 1) / 2);
        const w2 = set.weights[ki] ** 2 * g;
        const a = set.analytic === 'fft' ? analyticFFT(bufRe.subarray(start, start + nTimes)) : undefined;
        for (let t = 0; t < nTimes; t++) {
          const r = a ? a.re[t] : bufRe[start + t];
          const im = a ? a.im[t] : bufIm[start + t];
          const m2 = r * r + im * im;
          p[t] += w2 * m2;
          if (itcRe && itcIm && ki === 0) {
            const m = Math.sqrt(m2) || 1;
            itcRe[fi][t] += r / m;
            itcIm[fi][t] += im / m;
          }
        }
      });
    });
  }
  const n = trials.length;
  for (const p of power) for (let t = 0; t < nTimes; t++) p[t] /= n;
  const res: KernelTFRResult = { power };
  if (itcRe && itcIm) {
    res.itc = bank.map((_, fi) => Float64Array.from({ length: nTimes }, (_, t) => Math.hypot(itcRe[fi][t], itcIm[fi][t]) / n));
  }
  return res;
}

/**
 * Single-trial power, one trial at a time: calls `cb(trialIndex, power)` with power[f][t] for each
 * trial (zero padding, as tfrKernels). The arrays are reused between calls: copy what you keep.
 */
export function forEachTrialPower(
  trials: ArrayLike<number>[],
  bank: KernelSet[],
  cb: (trial: number, power: Float64Array[]) => void,
): void {
  const nTimes = trials[0].length;
  const maxLen = Math.max(...bank.flatMap((s) => s.kernels.map((k) => k.re.length)));
  const nfft = nextPow2(nTimes + maxLen - 1);
  const kFft = bank.map((s) =>
    s.kernels.map((k) => {
      const p = s.analytic === 'fft' ? padded(nfft, k.re) : padded(nfft, k.re, k.im);
      fft(p.re, p.im);
      return p;
    }),
  );
  const wNorm = bank.map((s) => s.weights.reduce((a, w) => a + w * w, 0));
  const power = bank.map(() => new Float64Array(nTimes));
  const bufRe = new Float64Array(nfft);
  const bufIm = new Float64Array(nfft);
  trials.forEach((x, tr) => {
    const X = padded(nfft, x);
    fft(X.re, X.im);
    bank.forEach((set, fi) => {
      const p = power[fi];
      p.fill(0);
      const g = set.scale / wNorm[fi];
      set.kernels.forEach((k, ki) => {
        const W = kFft[fi][ki];
        for (let i = 0; i < nfft; i++) {
          bufRe[i] = X.re[i] * W.re[i] - X.im[i] * W.im[i];
          bufIm[i] = X.re[i] * W.im[i] + X.im[i] * W.re[i];
        }
        ifft(bufRe, bufIm);
        const start = Math.floor((k.re.length - 1) / 2);
        const w2 = set.weights[ki] ** 2 * g;
        const a = set.analytic === 'fft' ? analyticFFT(bufRe.subarray(start, start + nTimes)) : undefined;
        for (let t = 0; t < nTimes; t++) {
          const r = a ? a.re[t] : bufRe[start + t];
          const im = a ? a.im[t] : bufIm[start + t];
          p[t] += w2 * (r * r + im * im);
        }
      });
    });
    cb(tr, power);
  });
}

function tfrKernelsReflect(trials: ArrayLike<number>[], bank: KernelSet[], opts: KernelTFROptions): KernelTFRResult {
  const n = trials[0].length;
  const maxHalf = Math.max(...bank.flatMap((s) => s.kernels.map((k) => Math.floor(k.re.length / 2))));
  const ext = Math.min(maxHalf, n - 1);
  const extended = trials.map((x) => {
    const y = new Float64Array(n + 2 * ext);
    for (let i = 0; i < ext; i++) {
      y[ext - 1 - i] = x[i + 1];
      y[ext + n + i] = x[n - 2 - i];
    }
    for (let i = 0; i < n; i++) y[ext + i] = x[i];
    return y;
  });
  const res = tfrKernels(extended, bank, { ...opts, pad: 'zero' });
  const crop = (rows: Float64Array[]) => rows.map((r) => r.slice(ext, ext + n));
  return { power: crop(res.power), itc: res.itc ? crop(res.itc) : undefined };
}

/* ---------- Resolution, measured from the kernels ---------- */

export interface KernelResolution {
  /** FWHM of the (taper-combined) amplitude envelope in time (s). */
  fwhmTime: number;
  /** FWHM of the amplitude frequency response (Hz). */
  fwhmFreq: number;
  /** Half-width containing 99% of the kernel's energy (s): how far edges contaminate the estimate. */
  support99: number;
  /** Envelope and response for plotting. */
  t: Float64Array;
  envelope: Float64Array;
  f: Float64Array;
  response: Float64Array;
}

function fwhmAround(x: ArrayLike<number>, y: ArrayLike<number>, iPeak: number): number {
  const half = y[iPeak] / 2;
  let i = iPeak;
  while (i > 0 && y[i] > half) i--;
  const left = i === iPeak ? x[i] : x[i] + ((half - y[i]) / (y[i + 1] - y[i] || 1)) * (x[i + 1] - x[i]);
  let j = iPeak;
  while (j < y.length - 1 && y[j] > half) j++;
  const right = j === iPeak ? x[j] : x[j - 1] + ((y[j - 1] - half) / (y[j - 1] - y[j] || 1)) * (x[j] - x[j - 1]);
  return right - left;
}

export function kernelResolution(set: KernelSet, sfreq: number): KernelResolution {
  const L = set.kernels[0].re.length;
  const c = (L - 1) / 2;
  const wn = set.weights.reduce((a, w) => a + w * w, 0);
  const t = Float64Array.from({ length: L }, (_, n) => (n - c) / sfreq);
  const env2 = new Float64Array(L);
  set.kernels.forEach((k, ki) => {
    const w2 = set.weights[ki] ** 2 / wn;
    for (let n = 0; n < L; n++) env2[n] += w2 * (k.re[n] ** 2 + k.im[n] ** 2);
  });
  const envelope = env2.map(Math.sqrt);
  let iMax = 0;
  for (let n = 0; n < L; n++) if (envelope[n] > envelope[iMax]) iMax = n;
  // Energy support around the centre.
  let total = 0;
  for (const v of env2) total += v;
  let acc = env2[Math.round(c)];
  let r = 0;
  while (acc < 0.99 * total && r < L) {
    r++;
    const a = Math.round(c) - r;
    const b = Math.round(c) + r;
    if (a >= 0) acc += env2[a];
    if (b < L) acc += env2[b];
  }

  const nfft = Math.max(8192, nextPow2(4 * L));
  const resp2 = new Float64Array(nfft / 2);
  set.kernels.forEach((k, ki) => {
    const p = padded(nfft, k.re, k.im);
    fft(p.re, p.im);
    const w2 = set.weights[ki] ** 2 / wn;
    for (let i = 0; i < nfft / 2; i++) resp2[i] += w2 * (p.re[i] ** 2 + p.im[i] ** 2);
  });
  const f = Float64Array.from({ length: nfft / 2 }, (_, i) => (i * sfreq) / nfft);
  const response = resp2.map(Math.sqrt);
  const i0 = Math.round((set.freq * nfft) / sfreq);
  let iPk = i0;
  const span = Math.round((nfft / sfreq) * Math.max(1, set.freq / 2));
  for (let i = Math.max(1, i0 - span); i < Math.min(nfft / 2, i0 + span); i++) if (response[i] > response[iPk]) iPk = i;
  return {
    fwhmTime: fwhmAround(t, envelope, iMax),
    fwhmFreq: fwhmAround(f, response, iPk),
    support99: r / sfreq,
    t,
    envelope,
    f,
    response,
  };
}

/** Complex output of one kernel applied to one signal ("same" mode, zero padding). */
export function convolveComplex(x: ArrayLike<number>, k: Kernel): { re: Float64Array; im: Float64Array } {
  const n = x.length;
  const L = k.re.length;
  const nfft = nextPow2(n + L - 1);
  const X = padded(nfft, x);
  const K = padded(nfft, k.re, k.im);
  fft(X.re, X.im);
  fft(K.re, K.im);
  for (let i = 0; i < nfft; i++) {
    const r = X.re[i] * K.re[i] - X.im[i] * K.im[i];
    X.im[i] = X.re[i] * K.im[i] + X.im[i] * K.re[i];
    X.re[i] = r;
  }
  ifft(X.re, X.im);
  const start = Math.floor((L - 1) / 2);
  return { re: X.re.slice(start, start + n), im: X.im.slice(start, start + n) };
}
