/**
 * How EDF (16-bit) and BDF (24-bit) store EEG, as MNE-Python's mne.export.export_raw writes it
 * (MNE 1.13 with edfio 0.4): every channel is stored as integers between a symmetric digital minimum
 * and maximum (±32767 for EDF, ±8388607 for BDF), with a physical minimum and maximum (µV) written in
 * the header that say which voltages those integers stand for. The step (resolution) is
 * (physical max − physical min) / (digital max − digital min).
 *
 * physical_range = 'auto' takes the minimum and maximum of all channels of the same type,
 * 'channelwise' those of each channel, and a fixed [min, max] clips the data to it first.
 * edfio rounds the physical minimum down and the maximum up to 8 characters (the header field width),
 * then stores round(data / gain − offset), rounding halves to even (NumPy).
 */
import { roundHalfEven } from './resample';

export type EdfFormat = 'EDF' | 'BDF';
export type PhysicalRange = 'auto' | 'channelwise' | [number, number];

export const DIGITAL_MAX: Record<EdfFormat, number> = { EDF: 32767, BDF: 8388607 };

/** edfio's _round_float_to_8_characters (value's decimal representation, as Python's str()). */
export function roundTo8Chars(value: number, roundFn: (v: number) => number): number {
  if (Number.isInteger(value)) return value;
  const s = String(value);
  if (/e/i.test(s)) return value; // not reached for EEG voltages in µV
  const intLen = s.indexOf('.');
  if (intLen === 8) return roundFn(value);
  const factor = 10 ** (8 - 1 - intLen);
  return roundFn(value * factor) / factor;
}

/** MNE passes µV as (V · 1e6); for data that start in µV this is (x · 1e-6) · 1e6. */
export const viaVolts = (uv: number) => uv * 1e-6 * 1e6;

/** Physical range of each channel, before edfio's 8-character rounding. */
export function physicalRanges(data: ArrayLike<number>[], types: string[], range: PhysicalRange): [number, number][] {
  const mm = (x: ArrayLike<number>) => {
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < x.length; i++) {
      if (x[i] < lo) lo = x[i];
      if (x[i] > hi) hi = x[i];
    }
    return [lo, hi] as [number, number];
  };
  let out: [number, number][];
  if (range === 'channelwise') out = data.map(mm);
  else if (range === 'auto') {
    const byType = new Map<string, [number, number]>();
    data.forEach((x, i) => {
      const [lo, hi] = mm(x);
      const cur = byType.get(types[i]) ?? [Infinity, -Infinity];
      byType.set(types[i], [Math.min(cur[0], lo), Math.max(cur[1], hi)]);
    });
    out = types.map((t) => [...byType.get(t)!] as [number, number]);
  } else return data.map(() => [range[0], range[1]]);
  return out.map(([lo, hi]) => (lo === hi ? [lo, hi + 1] : [lo, hi]));
}

export interface Quantized {
  /** Values read back (µV). */
  decoded: Float64Array;
  /** Physical min and max as written in the header (after 8-character rounding). */
  pmin: number;
  pmax: number;
  /** µV per digital step. */
  step: number;
  /** Samples outside a fixed physical range (clipped before writing). */
  nClipped: number;
}

/** Write one channel (µV, already scaled as MNE does) to EDF/BDF integers and read it back. */
export function quantize(x: ArrayLike<number>, range: [number, number], fmt: EdfFormat, clip: boolean): Quantized {
  const dmax = DIGITAL_MAX[fmt];
  const dmin = -dmax;
  const pmin = roundTo8Chars(range[0], Math.floor);
  const pmax = roundTo8Chars(range[1], Math.ceil);
  const gain = (pmax - pmin) / (dmax - dmin);
  const offset = pmax / gain - dmax;
  // reader (MNE read_raw_edf): value = digital · cal + (pmin − dmin · cal)
  const cal = (pmax - pmin) / (dmax - dmin);
  const off = pmin - dmin * cal;
  const n = x.length;
  const decoded = new Float64Array(n);
  let nClipped = 0;
  for (let i = 0; i < n; i++) {
    let v = x[i];
    if (clip) {
      if (v < range[0]) {
        v = range[0];
        nClipped++;
      } else if (v > range[1]) {
        v = range[1];
        nClipped++;
      }
    }
    let d = roundHalfEven(v / gain - offset);
    if (d > dmax) d = dmax; // cannot happen after clipping; guards rounding at the edges
    if (d < dmin) d = dmin;
    decoded[i] = d * cal + off;
  }
  return { decoded, pmin, pmax, step: gain, nClipped };
}

/** Export and read back every channel, as mne.export.export_raw + read_raw_edf/bdf. */
export function exportRoundTrip(data: ArrayLike<number>[], types: string[], range: PhysicalRange, fmt: EdfFormat): Quantized[] {
  const scaled = data.map((x) => Float64Array.from(x as ArrayLike<number>, viaVolts));
  const ranges = physicalRanges(scaled, types, range);
  return scaled.map((x, i) => quantize(x, ranges[i], fmt, Array.isArray(range)));
}

export function errorStats(orig: ArrayLike<number>, decoded: ArrayLike<number>): { maxAbs: number; rms: number } {
  let maxAbs = 0;
  let ss = 0;
  for (let i = 0; i < orig.length; i++) {
    const e = decoded[i] - orig[i];
    maxAbs = Math.max(maxAbs, Math.abs(e));
    ss += e * e;
  }
  return { maxAbs, rms: Math.sqrt(ss / orig.length) };
}
