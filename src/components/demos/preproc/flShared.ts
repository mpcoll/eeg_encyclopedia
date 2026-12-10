/**
 * Shared pieces for the filtering pages (preprocessing/filtering and compare-filters):
 * a filter specification that maps onto MNE's options, a cached designer, and a simulated ERP.
 */
import {
  butterSos,
  estimateRingingSamples,
  firFilter,
  iirFilter,
  minimumPhase,
  mneFir,
  sosfilt,
  type FirDesign,
  type Section,
} from '../../../lib/dsp/filterDesign';

export const SFREQ = 256;

export type Design = 'fir' | 'iir';
export type Phase = 'zero' | 'causal';

/** One filter, as MNE would apply it: raw.filter(l_freq, h_freq, method=..., phase=...). */
export interface FilterSpec {
  lFreq: number | null;
  hFreq: number | null;
  design: Design;
  phase: Phase;
  /** Butterworth order per pass (MNE's iir_params order). */
  order?: number;
  /** FIR transition bandwidths (Hz) or 'auto'. */
  lTrans?: number | 'auto';
  hTrans?: number | 'auto';
}

export interface Built {
  spec: FilterSpec;
  /** FIR taps (linear phase, or minimum phase if causal). */
  h?: Float64Array;
  fir?: FirDesign;
  /** IIR sections: one array per band (high-pass, low-pass), applied in cascade. */
  sos?: Section[];
}

const cache = new Map<string, Built>();

/** Design (and cache) the filter for a spec at SFREQ (or another rate). */
export function build(spec: FilterSpec, sfreq = SFREQ): Built {
  const key = JSON.stringify([spec, sfreq]);
  const hit = cache.get(key);
  if (hit) return hit;
  let out: Built;
  if (spec.lFreq == null && spec.hFreq == null) out = { spec };
  else if (spec.design === 'fir') {
    const fir = mneFir({ sfreq, lFreq: spec.lFreq, hFreq: spec.hFreq, lTrans: spec.lTrans ?? 'auto', hTrans: spec.hTrans ?? 'auto' });
    out = { spec, fir, h: spec.phase === 'causal' ? minimumPhase(fir.h) : fir.h };
  } else {
    const order = spec.order ?? 4;
    const nyq = sfreq / 2;
    const sos: Section[] = [];
    if (spec.lFreq != null) sos.push(...butterSos(order, spec.lFreq / nyq, 'highpass'));
    if (spec.hFreq != null) sos.push(...butterSos(order, spec.hFreq / nyq, 'lowpass'));
    out = { spec, sos };
  }
  if (cache.size > 60) cache.clear();
  cache.set(key, out);
  return out;
}

/**
 * Filter a signal that is zero outside the array (e.g. an ERP embedded in a long flat recording):
 * no edge padding, so the result inside the array is exact for FIR filters. For IIR filters the
 * array must extend long enough after the response for the backward pass (see tailSamples).
 */
export function applyZeroPadded(b: Built, x: ArrayLike<number>): Float64Array {
  if (b.h) return firFilter(b.h, x, b.spec.phase === 'causal' ? 'minimum' : 'zero', false);
  if (b.sos) return b.spec.phase === 'causal' ? sosfilt(b.sos, x) : iirFilter(b.sos, x, 'zero', 0);
  return Float64Array.from(x as ArrayLike<number>);
}

/** Samples a filter keeps ringing after an input ends (half the FIR length, or MNE's IIR estimate). */
export function tailSamples(b: Built): number {
  if (b.h) return b.h.length;
  if (b.sos) return estimateRingingSamples(b.sos);
  return 0;
}

/* ---------------------------------------------------------------- simulated ERP */

export interface ErpComponent {
  name: string;
  /** Peak latency (ms). */
  lat: number;
  /** Amplitude (µV). */
  amp: number;
  /** Width: SD of the Gaussian (ms). */
  sd: number;
}

/** A visual ERP at a parietal site: P1, N1, P2 and a broad P3 (simulated, Gaussian components). */
export const ERP_COMPONENTS: ErpComponent[] = [
  { name: 'P1', lat: 100, amp: 2.5, sd: 14 },
  { name: 'N1', lat: 165, amp: -3.5, sd: 18 },
  { name: 'P2', lat: 230, amp: 2, sd: 25 },
  { name: 'P3', lat: 450, amp: 8, sd: 110 },
];

export function erpAt(tMs: number, comps: ErpComponent[]): number {
  let v = 0;
  for (const c of comps) v += c.amp * Math.exp(-0.5 * ((tMs - c.lat) / c.sd) ** 2);
  return v;
}

/**
 * An ERP embedded in a flat recording sampled at SFREQ, from `t0` to `t1` seconds.
 * Returns times (s) and values (µV).
 */
export function erpSignal(comps: ErpComponent[], t0: number, t1: number, sfreq = SFREQ) {
  const n0 = Math.round(t0 * sfreq);
  const n1 = Math.round(t1 * sfreq);
  const t = new Float64Array(n1 - n0 + 1);
  const x = new Float64Array(n1 - n0 + 1);
  for (let i = 0; i < t.length; i++) {
    t[i] = (n0 + i) / sfreq;
    x[i] = erpAt(t[i] * 1000, comps);
  }
  return { t, x, i0: -n0 };
}

/** Filter an ERP exactly (long enough array for the filter's tails), then cut [t0, t1] s for display. */
export function filterErp(spec: FilterSpec, comps: ErpComponent[], t0: number, t1: number, sfreq = SFREQ) {
  const b = build(spec, sfreq);
  const tail = tailSamples(b) / sfreq;
  // FIR: the result inside the array is exact whatever its length. IIR: the forward pass must decay
  // before the array ends, and the backward pass before it starts.
  const pre = b.sos && spec.phase === 'zero' ? Math.min(tail, 600) + 1 : 1;
  const post = b.sos ? Math.min(tail, 600) + 2 : 2;
  const long = erpSignal(comps, Math.min(t0, -pre), Math.max(t1, post), sfreq);
  const y = applyZeroPadded(b, long.x);
  const a = Math.round(t0 * sfreq) + long.i0;
  const e = Math.round(t1 * sfreq) + long.i0;
  return {
    t: Array.from(long.t.slice(a, e + 1)),
    truth: Array.from(long.x.slice(a, e + 1)),
    y: Array.from(y.slice(a, e + 1)),
    built: b,
  };
}

/* ---------------------------------------------------------------- measures */

export function peakIn(t: number[], y: number[], w0: number, w1: number, sign: 1 | -1) {
  let best = -Infinity;
  let at = NaN;
  for (let i = 0; i < t.length; i++)
    if (t[i] >= w0 && t[i] <= w1 && sign * y[i] > best) {
      best = sign * y[i];
      at = t[i];
    }
  return { amp: sign * best, lat: at };
}

export function maxAbsIn(t: number[], y: number[], w0: number, w1: number) {
  let m = 0;
  let at = NaN;
  for (let i = 0; i < t.length; i++)
    if (t[i] >= w0 && t[i] <= w1 && Math.abs(y[i]) > Math.abs(m)) {
      m = y[i];
      at = t[i];
    }
  return { v: m, at };
}

export function meanIn(t: number[], y: number[], w0: number, w1: number) {
  let s = 0;
  let n = 0;
  for (let i = 0; i < t.length; i++)
    if (t[i] >= w0 && t[i] <= w1) {
      s += y[i];
      n++;
    }
  return n ? s / n : NaN;
}

/** Label of a spec, e.g. "0.1 Hz high-pass, FIR, zero-phase". */
export function specLabel(s: FilterSpec): string {
  const band =
    s.lFreq != null && s.hFreq != null
      ? `${s.lFreq}–${s.hFreq} Hz band-pass`
      : s.lFreq != null
        ? `${s.lFreq} Hz high-pass`
        : s.hFreq != null
          ? `${s.hFreq} Hz low-pass`
          : 'no filter';
  if (s.lFreq == null && s.hFreq == null) return band;
  const d = s.design === 'fir' ? 'FIR' : `Butterworth order ${s.order ?? 4}`;
  return `${band}, ${d}, ${s.phase === 'zero' ? 'zero-phase' : 'causal'}`;
}

/** Thin a series to at most n points for plotting (keeps the first and last). */
export function thin<T>(a: T[], n = 1500): T[] {
  if (a.length <= n) return a;
  const step = (a.length - 1) / (n - 1);
  return Array.from({ length: n }, (_, i) => a[Math.round(i * step)]);
}

/** Python literal for a value (None for null). */
export const py = (v: number | null | undefined) => (v == null ? 'None' : String(v));
