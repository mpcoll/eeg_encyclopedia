/**
 * Shared helpers for the demos of the preprocessing/import-inspection page.
 */
import { interpolate, splineMatrix } from '../erp/ecTopo';
import { gridPoints } from '../foundations/HeadMap';
import { welch } from '../../../lib/dsp/spectrum';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';

const GRID_PTS = gridPoints();

/** Spline interpolation matrix onto the HeadMap grid, masked 10° beyond the lowest electrode. */
export function maskedSpline(u: Vec3[]) {
  const maxAng = Math.max(...u.map((e) => Math.acos(e[2] / Math.hypot(e[0], e[1], e[2]))));
  const lim = Math.cos(Math.min(Math.PI, maxAng + (10 * Math.PI) / 180));
  return splineMatrix(u, GRID_PTS.map((g) => (g && g[2] >= lim ? g : null)));
}

export { interpolate };

/** The frequency bands of the channel overview (Hz). */
export const II_BANDS = [
  { id: 'slow', short: 'Drift', label: 'Slow drift, 0.1–1 Hz', lo: 0.1, hi: 1 },
  { id: 'eeg', short: 'EEG', label: 'EEG, 1–30 Hz', lo: 1, hi: 30 },
  { id: 'line', short: '60 Hz', label: 'Line noise, 59–61 Hz', lo: 59, hi: 61 },
  { id: 'high', short: 'High', label: 'High frequency, 70–120 Hz', lo: 70, hi: 120 },
] as const;
export type IIBand = (typeof II_BANDS)[number]['id'];
/** A channel is flagged when its band power exceeds the median channel's by this much. */
export const II_FLAG_DB = 10;

/** Welch spectra (4 s Hamming segments, as MNE's compute_psd with n_fft=1024 at 256 Hz), µV²/Hz. */
export function channelSpectra(data: Float64Array[], sfreq: number) {
  const n = Math.round(4 * sfreq);
  const ps = data.map((x) => welch(x, sfreq, { nFft: n, nPerSeg: n, window: 'hamming' }));
  return { freqs: Array.from(ps[0].freqs), psd: ps.map((p) => p.psd) };
}

const median = (v: number[]) => {
  const s = [...v].sort((a, b) => a - b);
  const m = s.length;
  return m % 2 ? s[(m - 1) / 2] : 0.5 * (s[m / 2 - 1] + s[m / 2]);
};

/** Band power of every channel in dB, and relative to the median channel. */
export function bandTable(freqs: number[], psd: Float64Array[]) {
  const out = {} as Record<IIBand, { db: number[]; rel: number[] }>;
  for (const b of II_BANDS) {
    const db = psd.map((p) => {
      let s = 0;
      let c = 0;
      freqs.forEach((f, k) => {
        if (f >= b.lo && f <= b.hi) (s += p[k]), c++;
      });
      return 10 * Math.log10(s / c);
    });
    const med = median(db);
    out[b.id] = { db, rel: db.map((v) => v - med) };
  }
  return out;
}
