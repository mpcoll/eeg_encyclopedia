/**
 * Morlet wavelet time-frequency decomposition via FFT convolution.
 * Mirrors mne.time_frequency.tfr_array_morlet (mode "same", no decimation).
 */
import { fft, ifft, nextPow2, padded } from './fft';
import { morlet, type WaveletNorm } from './morlet';

export interface TFROptions {
  sfreq: number;
  freqs: number[];
  nCycles: number[] | number;
  norm?: WaveletNorm;
  /** See morlet(): MNE's zero_mean. Default true, as in MNE ≥ 1.8 (tfr_array_morlet and Epochs.compute_tfr). */
  zeroMean?: boolean;
  /** Compute inter-trial phase coherence as well as power. */
  itc?: boolean;
  /**
   * How the signal is extended beyond its edges before convolution:
   * 'zero' (MNE's behaviour) or 'reflect' (mirror the data at each edge).
   */
  pad?: 'zero' | 'reflect';
}

export interface TFRResult {
  /** power[f][t], averaged over trials (total power). */
  power: Float64Array[];
  /** itc[f][t] in [0, 1], if requested. */
  itc?: Float64Array[];
  freqs: number[];
  nCycles: number[];
}

/**
 * Convolve each trial with each wavelet and average |coef|² over trials.
 * `trials` is an array of equal-length real signals.
 */
export function tfrMorlet(trials: ArrayLike<number>[], opts: TFROptions): TFRResult {
  if (opts.pad === 'reflect') return tfrReflect(trials, opts);
  const { sfreq, freqs, norm = 'mne', zeroMean = true, itc = false } = opts;
  const nCycles = typeof opts.nCycles === 'number' ? freqs.map(() => opts.nCycles as number) : opts.nCycles;
  const nTimes = trials[0].length;
  const wavelets = freqs.map((f, i) => morlet(sfreq, f, nCycles[i], norm, zeroMean));
  const maxLen = Math.max(...wavelets.map((w) => w.re.length));
  const nfft = nextPow2(nTimes + maxLen - 1);

  const wFft = wavelets.map((w) => {
    const p = padded(nfft, w.re, w.im);
    fft(p.re, p.im);
    return p;
  });

  const power = freqs.map(() => new Float64Array(nTimes));
  const itcRe = itc ? freqs.map(() => new Float64Array(nTimes)) : undefined;
  const itcIm = itc ? freqs.map(() => new Float64Array(nTimes)) : undefined;

  const bufRe = new Float64Array(nfft);
  const bufIm = new Float64Array(nfft);

  for (const x of trials) {
    const X = padded(nfft, x);
    fft(X.re, X.im);
    for (let fi = 0; fi < freqs.length; fi++) {
      const W = wFft[fi];
      for (let k = 0; k < nfft; k++) {
        bufRe[k] = X.re[k] * W.re[k] - X.im[k] * W.im[k];
        bufIm[k] = X.re[k] * W.im[k] + X.im[k] * W.re[k];
      }
      ifft(bufRe, bufIm);
      // "same" mode: centre the full convolution (length nTimes + L − 1) on nTimes samples.
      const L = wavelets[fi].re.length;
      const start = Math.floor((nTimes + L - 1 - nTimes) / 2);
      const p = power[fi];
      for (let t = 0; t < nTimes; t++) {
        const r = bufRe[start + t];
        const i = bufIm[start + t];
        const mag2 = r * r + i * i;
        p[t] += mag2;
        if (itcRe && itcIm) {
          const mag = Math.sqrt(mag2) || 1;
          itcRe[fi][t] += r / mag;
          itcIm[fi][t] += i / mag;
        }
      }
    }
  }

  const n = trials.length;
  for (const p of power) for (let t = 0; t < nTimes; t++) p[t] /= n;
  const result: TFRResult = { power, freqs, nCycles };
  if (itcRe && itcIm) {
    result.itc = freqs.map((_, fi) => {
      const out = new Float64Array(nTimes);
      for (let t = 0; t < nTimes; t++) out[t] = Math.hypot(itcRe[fi][t], itcIm[fi][t]) / n;
      return out;
    });
  }
  return result;
}

/** Mirror each trial at both edges, decompose, then crop back to the original length. */
function tfrReflect(trials: ArrayLike<number>[], opts: TFROptions): TFRResult {
  const n = trials[0].length;
  const nCycles = typeof opts.nCycles === 'number' ? opts.freqs.map(() => opts.nCycles as number) : opts.nCycles;
  const maxHalf = Math.max(...opts.freqs.map((f, i) => edgeSamples(opts.sfreq, f, nCycles[i], 5)));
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
  const res = tfrMorlet(extended, { ...opts, pad: 'zero' });
  const crop = (rows: Float64Array[]) => rows.map((r) => r.slice(ext, ext + n));
  return { ...res, power: crop(res.power), itc: res.itc ? crop(res.itc) : undefined };
}

/**
 * Number of samples at each edge where the wavelet (±3σt) extends beyond the data,
 * i.e. where estimates are affected by zero-padding.
 */
export function edgeSamples(sfreq: number, freq: number, nCycles: number, k = 3): number {
  return Math.ceil(k * (nCycles / (2 * Math.PI * freq)) * sfreq);
}
