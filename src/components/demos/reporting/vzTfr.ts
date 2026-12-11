/**
 * Single-trial Morlet power and a per-pixel test against the baseline, for the TF display demo.
 * The convolution mirrors src/lib/dsp/tfr.ts (MNE's tfr_array_morlet, mode "same").
 */
import { fft, ifft, nextPow2, padded } from '../../../lib/dsp/fft';
import { morlet } from '../../../lib/dsp/morlet';
import { pTwoSided } from '../../../lib/dsp/stats';

/** power[trial][f][tDecim] for samples 0, decim, 2·decim, … */
export function trialPower(trials: ArrayLike<number>[], sfreq: number, freqs: number[], nCycles: number[], decim: number): Float64Array[][] {
  const nTimes = trials[0].length;
  const wavelets = freqs.map((f, i) => morlet(sfreq, f, nCycles[i], 'mne', true));
  const nfft = nextPow2(nTimes + Math.max(...wavelets.map((w) => w.re.length)) - 1);
  const wF = wavelets.map((w) => {
    const p = padded(nfft, w.re, w.im);
    fft(p.re, p.im);
    return p;
  });
  const nOut = Math.ceil(nTimes / decim);
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  return trials.map((x) => {
    const X = padded(nfft, x);
    fft(X.re, X.im);
    return freqs.map((_, fi) => {
      const W = wF[fi];
      for (let k = 0; k < nfft; k++) {
        re[k] = X.re[k] * W.re[k] - X.im[k] * W.im[k];
        im[k] = X.re[k] * W.im[k] + X.im[k] * W.re[k];
      }
      ifft(re, im);
      const L = wavelets[fi].re.length;
      const start = Math.floor((L - 1) / 2);
      const out = new Float64Array(nOut);
      for (let j = 0; j < nOut; j++) {
        const t = start + j * decim;
        out[j] = re[t] * re[t] + im[t] * im[t];
      }
      return out;
    });
  });
}

export type TfUnit = 'db' | 'percent' | 'zscore';

/** Baseline-normalized average power (rows = frequencies), as mne's rescale on the average. */
export function normalizedAverage(power: Float64Array[][], baseIdx: number[], unit: TfUnit): Float64Array[] {
  const nF = power[0].length;
  const nT = power[0][0].length;
  const n = power.length;
  return Array.from({ length: nF }, (_, f) => {
    const avg = new Float64Array(nT);
    for (const p of power) for (let t = 0; t < nT; t++) avg[t] += p[f][t] / n;
    const b = baseIdx.reduce((s, t) => s + avg[t], 0) / baseIdx.length;
    if (unit === 'db') return avg.map((v) => 10 * Math.log10(v / b));
    if (unit === 'percent') return avg.map((v) => (100 * (v - b)) / b);
    const sd = Math.sqrt(baseIdx.reduce((s, t) => s + (avg[t] - b) ** 2, 0) / baseIdx.length);
    return avg.map((v) => (v - b) / sd);
  });
}

/**
 * Per-pixel one-sample t-test across trials of the single-trial change in dB from that trial's own
 * baseline mean. Returns t and two-sided p for each [f][t].
 */
export function pixelTests(power: Float64Array[][], baseIdx: number[]): { t: Float64Array[]; p: Float64Array[] } {
  const n = power.length;
  const nF = power[0].length;
  const nT = power[0][0].length;
  const t: Float64Array[] = [];
  const p: Float64Array[] = [];
  for (let f = 0; f < nF; f++) {
    const s1 = new Float64Array(nT);
    const s2 = new Float64Array(nT);
    for (const tr of power) {
      const row = tr[f];
      const b = baseIdx.reduce((s, k) => s + row[k], 0) / baseIdx.length;
      for (let k = 0; k < nT; k++) {
        const d = 10 * Math.log10(row[k] / b);
        s1[k] += d;
        s2[k] += d * d;
      }
    }
    const tr = new Float64Array(nT);
    const pr = new Float64Array(nT);
    for (let k = 0; k < nT; k++) {
      const m = s1[k] / n;
      const sd = Math.sqrt(Math.max(0, (s2[k] - n * m * m) / (n - 1)));
      tr[k] = sd > 0 ? m / (sd / Math.sqrt(n)) : 0;
      pr[k] = pTwoSided(tr[k], n - 1);
    }
    t.push(tr);
    p.push(pr);
  }
  return { t, p };
}
