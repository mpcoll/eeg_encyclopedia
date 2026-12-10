/**
 * Measures used on the compare-erp-measures page. The standard measures come from
 * src/lib/dsp/erpMeasures.ts (shared with the "Measuring ERPs" page); this file adds the two
 * measures of Clayson et al. (2013) that the shared library does not have (adaptive mean and
 * centroid latency), a common set of named measures for the demos, and small statistics helpers.
 * All measures here look for a positive component; times are in seconds.
 */
import { area, fractionalAreaLatency, fractionalPeakLatency, localPeak, meanAmplitude, peak, windowIdx } from '../../../lib/dsp/erpMeasures';

export interface Win {
  t0: number;
  t1: number;
}

/** Mean voltage in ±half s around the (positive) peak in the window: the adaptive mean. */
export function adaptiveMean(y: ArrayLike<number>, t: ArrayLike<number>, w: Win, half: number): number {
  const p = peak(y, t, w.t0, w.t1, 'pos');
  return meanAmplitude(y, t, p.latency - half, p.latency + half);
}

/**
 * Centroid latency: the voltage-weighted mean time in the window, Σ t·y₊ / Σ y₊, using the positive
 * part y₊ = max(y, 0) so that the denominator cannot approach zero on noisy waveforms.
 */
export function centroidLatency(y: ArrayLike<number>, t: ArrayLike<number>, w: Win): number {
  const [i0, i1] = windowIdx(t, w.t0, w.t1);
  let num = 0;
  let den = 0;
  for (let i = i0; i <= i1; i++) {
    if (y[i] <= 0) continue;
    num += t[i] * y[i];
    den += y[i];
  }
  return den > 0 ? num / den : NaN;
}

export type MeasureId = 'peak' | 'local' | 'mean' | 'area' | 'adaptive' | 'peakLat' | 'fpl' | 'fal' | 'centroid';

export interface MeasureDef {
  id: MeasureId;
  label: string;
  kind: 'amplitude' | 'latency';
  unit: string;
  /** Score of a waveform (latencies in ms). NaN when the measure is undefined for this waveform. */
  f: (y: ArrayLike<number>, t: ArrayLike<number>, w: Win) => number;
}

/** Local-peak neighbourhood: ±3 samples (±12 ms at 250 Hz), the shared library's default. */
export const LOCAL_K = 3;
/** Half-width of the adaptive-mean window (s). */
export const ADAPTIVE_HALF = 0.02;

export const MEASURES: Record<MeasureId, MeasureDef> = {
  peak: { id: 'peak', label: 'Peak amplitude', kind: 'amplitude', unit: 'µV', f: (y, t, w) => peak(y, t, w.t0, w.t1, 'pos').amplitude },
  local: {
    id: 'local',
    label: 'Local peak amplitude',
    kind: 'amplitude',
    unit: 'µV',
    f: (y, t, w) => (localPeak(y, t, w.t0, w.t1, 'pos', LOCAL_K) ?? { amplitude: NaN }).amplitude,
  },
  mean: { id: 'mean', label: 'Mean amplitude', kind: 'amplitude', unit: 'µV', f: (y, t, w) => meanAmplitude(y, t, w.t0, w.t1) },
  area: { id: 'area', label: 'Positive area', kind: 'amplitude', unit: 'µV·ms', f: (y, t, w) => 1000 * area(y, t, w.t0, w.t1, 'positive') },
  adaptive: { id: 'adaptive', label: 'Adaptive mean (±20 ms)', kind: 'amplitude', unit: 'µV', f: (y, t, w) => adaptiveMean(y, t, w, ADAPTIVE_HALF) },
  peakLat: { id: 'peakLat', label: 'Peak latency', kind: 'latency', unit: 'ms', f: (y, t, w) => 1000 * peak(y, t, w.t0, w.t1, 'pos').latency },
  fpl: { id: 'fpl', label: '50% peak latency', kind: 'latency', unit: 'ms', f: (y, t, w) => 1000 * fractionalPeakLatency(y, t, w.t0, w.t1, 0.5, 'pos') },
  fal: { id: 'fal', label: '50% area latency', kind: 'latency', unit: 'ms', f: (y, t, w) => 1000 * fractionalAreaLatency(y, t, w.t0, w.t1, 0.5, 'pos') },
  centroid: { id: 'centroid', label: 'Centroid latency', kind: 'latency', unit: 'ms', f: (y, t, w) => 1000 * centroidLatency(y, t, w) },
};

/* ---------- small statistics helpers ---------- */

/** Finite values only. */
export const finite = (a: ArrayLike<number>) => Array.from(a).filter(Number.isFinite);

export function mean(a: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i];
  return s / a.length;
}

export function sd(a: ArrayLike<number>): number {
  const m = mean(a);
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - m) ** 2;
  return Math.sqrt(s / (a.length - 1));
}

export function pearson(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const ma = mean(a);
  const mb = mean(b);
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (let i = 0; i < a.length; i++) {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) ** 2;
    sbb += (b[i] - mb) ** 2;
  }
  return sab / Math.sqrt(saa * sbb);
}

/** Spearman–Brown: reliability of a score built from twice as many trials as each half. */
export const spearmanBrown = (r: number) => (2 * r) / (1 + r);

/** Root mean square, used to aggregate single-participant SMEs (Luck et al., 2021). */
export function rms(a: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * a[i];
  return Math.sqrt(s / a.length);
}
