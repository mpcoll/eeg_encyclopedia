/**
 * Bad-channel detection and electrode-bridge screening (preprocessing/bad-channels page).
 *
 * The detection metrics follow the PREP pipeline (Bigdely-Shamlo et al., 2015) as implemented in
 * pyprep's NoisyChannels: robust z-scores of channel amplitude (deviation) and of high-frequency
 * noise, and windowed maximum correlations. Quantiles use the MATLAB convention, as pyprep does.
 * Checked against pyprep on identical inputs in __tests__/badChannels.test.ts.
 *
 * Electrical distance is the variance of the difference between two channels (Tenke & Kayser,
 * 2001), as in MNE's compute_bridged_electrodes.
 */
import { fft, ifft, nextPow2 } from './fft';

export const IQR_TO_SD = 0.7413;
export const MAD_TO_SD = 1.4826;

type Signal = ArrayLike<number>;

function sorted(x: Signal): Float64Array {
  return Float64Array.from(x).sort();
}

export function median(x: Signal): number {
  const s = sorted(x);
  const n = s.length;
  if (!n) return NaN;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

/** Quantile with MATLAB's sample adjustment (pyprep's _mat_quantile). */
export function matQuantile(x: Signal, q: number): number {
  const s = sorted(x);
  const n = s.length;
  if (n === 0) return NaN;
  if (n === 1) return s[0];
  const qAdj = ((q - 0.5) * n) / (n - 1) + 0.5;
  const exact = (n - 1) * Math.min(1, Math.max(0, qAdj));
  const lo = Math.floor(exact);
  const hi = Math.ceil(exact);
  return s[lo] + (s[hi] - s[lo]) * (exact - lo);
}

export const matIqr = (x: Signal) => matQuantile(x, 0.75) - matQuantile(x, 0.25);

/** Median absolute deviation from the median (scale 1). */
export function mad(x: Signal): number {
  const m = median(x);
  const d = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) d[i] = Math.abs(x[i] - m);
  return median(d);
}

/** Robust standard deviation: 0.7413 × IQR. */
export const robustSd = (x: Signal) => matIqr(x) * IQR_TO_SD;

/**
 * Deviation criterion: robust z-score of each channel's robust SD, relative to all channels.
 * PREP flags |z| > 5.
 */
export function deviationZ(data: Signal[]): { amplitude: number[]; z: number[] } {
  const amplitude = data.map(robustSd);
  const med = median(amplitude);
  const sd = matIqr(amplitude) * IQR_TO_SD;
  return { amplitude, z: amplitude.map((a) => (a - med) / sd) };
}

/**
 * High-frequency noise criterion: ratio of the MAD of the high-frequency part (data − low-passed)
 * to the MAD of the low-passed part, as a robust z-score (median and 1.4826 × MAD across channels).
 * PREP flags z > 5.
 */
export function hfNoiseZ(data: Signal[], lowpassed: Signal[]): { ratio: number[]; z: number[] } {
  const ratio = data.map((x, c) => {
    const lp = lowpassed[c];
    const hf = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++) hf[i] = x[i] - lp[i];
    return mad(hf) / mad(lp);
  });
  const med = median(ratio);
  const sd = median(ratio.map((v) => Math.abs(v - med))) * MAD_TO_SD;
  return { ratio, z: ratio.map((v) => (v - med) / sd) };
}

/** Pearson correlations between all pairs of channels over samples [i0, i1). */
function corrMatrix(data: Signal[], i0: number, i1: number): Float64Array[] {
  const n = data.length;
  const len = i1 - i0;
  const z = data.map((x) => {
    let m = 0;
    for (let i = i0; i < i1; i++) m += x[i];
    m /= len;
    const y = new Float64Array(len);
    let ss = 0;
    for (let i = 0; i < len; i++) {
      y[i] = x[i0 + i] - m;
      ss += y[i] * y[i];
    }
    const s = Math.sqrt(ss);
    for (let i = 0; i < len; i++) y[i] = s > 0 ? y[i] / s : 0;
    return y;
  });
  const R = Array.from({ length: n }, () => new Float64Array(n));
  for (let a = 0; a < n; a++)
    for (let b = a; b < n; b++) {
      let s = 0;
      const za = z[a];
      const zb = z[b];
      for (let i = 0; i < len; i++) s += za[i] * zb[i];
      R[a][b] = s;
      R[b][a] = s;
    }
  return R;
}

/**
 * Correlation criterion: for each non-overlapping window of `winSize` samples, the 98th percentile
 * of each channel's absolute correlations with the other channels (its "maximum correlation").
 * Returns [channel][window]. The window count follows pyprep (windows that fit after sample 1).
 */
export function maxCorrelations(lowpassed: Signal[], winSize: number): Float64Array[] {
  const nCh = lowpassed.length;
  const nS = lowpassed[0].length;
  let nWin = 0;
  for (let off = 1; off < nS - winSize; off += winSize) nWin++;
  const out = Array.from({ length: nCh }, () => new Float64Array(nWin));
  for (let w = 0; w < nWin; w++) {
    const R = corrMatrix(lowpassed, w * winSize, (w + 1) * winSize);
    for (let c = 0; c < nCh; c++) {
      const row = Float64Array.from(R[c], (v, k) => (k === c ? 0 : Math.abs(v)));
      out[c][w] = matQuantile(row, 0.98);
    }
  }
  return out;
}

/** Fraction of windows whose maximum correlation is below `threshold` (PREP: 0.4; bad if > 1%). */
export const badWindowFraction = (maxCorr: ArrayLike<number>, threshold = 0.4) => {
  let k = 0;
  for (let i = 0; i < maxCorr.length; i++) if (maxCorr[i] < threshold) k++;
  return maxCorr.length ? k / maxCorr.length : 0;
};

/** Subtract the mean of the channels in `use` (all by default) from every channel. */
export function averageReference(data: Signal[], use?: boolean[]): Float64Array[] {
  const n = data[0].length;
  const ref = new Float64Array(n);
  let k = 0;
  data.forEach((x, c) => {
    if (use && !use[c]) return;
    k++;
    for (let i = 0; i < n; i++) ref[i] += x[i];
  });
  for (let i = 0; i < n; i++) ref[i] /= k || 1;
  return data.map((x) => Float64Array.from(x, (v, i) => v - ref[i]));
}

/**
 * Zero-phase FFT filter with raised-cosine transitions, applied to a mirror-padded copy of the
 * signal (to limit wrap-around at the edges). `gain(f)` gives the magnitude response.
 */
function fftFilter(x: Signal, sfreq: number, gain: (f: number) => number): Float64Array {
  const n = x.length;
  const pad = Math.min(n - 1, Math.round(sfreq * 2));
  const total = n + 2 * pad;
  const N = nextPow2(total);
  // Remove the mean, mirror-pad, and taper the pads to zero so that the zero-padding up to N is
  // continuous with the data (large DC offsets would otherwise leak into the result).
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  for (let i = 0; i < total; i++) {
    const j = i - pad;
    const v = (j < 0 ? x[-j] : j >= n ? x[2 * n - 2 - j] : x[j]) - mean;
    const d = j < 0 ? -j : j >= n ? j - n + 1 : 0; // distance into the pad
    re[i] = d ? v * (0.5 + 0.5 * Math.cos((Math.PI * d) / (pad + 1))) : v;
  }
  fft(re, im);
  for (let k = 0; k < N; k++) {
    const f = (Math.min(k, N - k) * sfreq) / N;
    const g = gain(f);
    re[k] *= g;
    im[k] *= g;
  }
  ifft(re, im);
  const g0 = gain(0);
  return Float64Array.from(re.subarray(pad, pad + n), (v) => v + g0 * mean);
}

const ramp = (f: number, f0: number, f1: number) => (f <= f0 ? 0 : f >= f1 ? 1 : 0.5 - 0.5 * Math.cos((Math.PI * (f - f0)) / (f1 - f0)));

/** Low-pass: full gain below `pass`, zero above `stop` (PREP's 50 Hz filter passes 45 and stops 50). */
export const lowpass = (x: Signal, sfreq: number, pass = 45, stop = 50) => fftFilter(x, sfreq, (f) => 1 - ramp(f, pass, stop));

/** Band-pass with raised-cosine edges between lo0–lo1 and hi0–hi1 Hz. */
export const bandpass = (x: Signal, sfreq: number, lo0: number, lo1: number, hi0: number, hi1: number) =>
  fftFilter(x, sfreq, (f) => ramp(f, lo0, lo1) * (1 - ramp(f, hi0, hi1)));

/** High-pass: zero below `stop`, full gain above `pass`. */
export const highpass = (x: Signal, sfreq: number, stop = 0.5, pass = 1) => fftFilter(x, sfreq, (f) => ramp(f, stop, pass));

/**
 * Electrical distance (variance of the difference waveform, in the squared unit of the data) for
 * every pair of channels in every epoch of `epochLen` samples. Returns ed[epoch][a][b] (a < b; NaN
 * on and below the diagonal, as MNE).
 */
export function electricalDistance(data: Signal[], epochLen: number): Float64Array[][] {
  const nCh = data.length;
  const nEp = Math.floor(data[0].length / epochLen);
  const out: Float64Array[][] = [];
  for (let e = 0; e < nEp; e++) {
    const i0 = e * epochLen;
    const m = Array.from({ length: nCh }, () => new Float64Array(nCh).fill(NaN));
    for (let a = 0; a < nCh; a++)
      for (let b = a + 1; b < nCh; b++) {
        let s = 0;
        let s2 = 0;
        for (let i = i0; i < i0 + epochLen; i++) {
          const d = data[a][i] - data[b][i];
          s += d;
          s2 += d * d;
        }
        const mean = s / epochLen;
        m[a][b] = s2 / epochLen - mean * mean;
      }
    out.push(m);
  }
  return out;
}

/** Pairs whose electrical distance is below `cutoff` in more than `fraction` of the epochs. */
export function bridgedPairs(ed: Float64Array[][], cutoff: number, fraction = 0.5): [number, number][] {
  if (!ed.length) return [];
  const nCh = ed[0].length;
  const pairs: [number, number][] = [];
  for (let a = 0; a < nCh; a++)
    for (let b = a + 1; b < nCh; b++) {
      let k = 0;
      for (const m of ed) if (m[a][b] < cutoff) k++;
      if (k / ed.length > fraction) pairs.push([a, b]);
    }
  return pairs;
}

/** Correlation between two signals. */
export function corr(a: Signal, b: Signal): number {
  const R = corrMatrix([a, b], 0, Math.min(a.length, b.length));
  return R[0][1];
}

/**
 * Gaussian kernel density estimate with Scott's bandwidth (n^(-1/5) × the sample SD), as
 * scipy.stats.gaussian_kde with its default bw_method. Returns the density function.
 */
export function gaussianKde(values: Signal): (x: number) => number {
  const n = values.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += values[i];
  m /= n;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += (values[i] - m) ** 2;
  const h = Math.sqrt(ss / (n - 1)) * n ** -0.2;
  const k = 1 / (n * h * Math.sqrt(2 * Math.PI));
  const v = Float64Array.from(values);
  return (x: number) => {
    let s = 0;
    for (let i = 0; i < n; i++) {
      const z = (x - v[i]) / h;
      s += Math.exp(-0.5 * z * z);
    }
    return s * k;
  };
}

/**
 * Threshold for electrode bridging, following MNE's compute_bridged_electrodes: a Gaussian KDE of
 * all electrical distances below `lmCutoff` (µV²), and the local minimum of that density. MNE finds
 * the minimum with scipy's minimize_scalar; here the density is scanned on a grid and the first
 * interior local minimum is taken. Returns null when MNE would stop early (fewer values below the
 * cutoff than `epochThreshold` × the number of epochs) or when the density has no interior minimum.
 */
export function edLocalMinimum(
  ed: Float64Array[][],
  lmCutoff = 16,
  epochThreshold = 0.5,
  step = 0.02,
): { threshold: number; kde: (x: number) => number; below: number[] } | null {
  const below: number[] = [];
  for (const m of ed) for (const row of m) for (const v of row) if (v < lmCutoff) below.push(v);
  if (below.length / ed.length < epochThreshold || below.length < 2) return null;
  const kde = gaussianKde(below);
  let prev = kde(step);
  let cur = kde(2 * step);
  for (let x = 3 * step; x < lmCutoff; x += step) {
    const next = kde(x);
    if (cur < prev && cur <= next) return { threshold: x - step, kde, below };
    prev = cur;
    cur = next;
  }
  return null;
}
