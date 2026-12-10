/**
 * Overlap correction: the continuous ERP CORE P3 data (public/data/glm_overlap_p3.*, made by
 * data/scripts/make_overlap_data.py) and a simulator of overlapping responses. Pure functions apart
 * from the loader; tested in src/lib/dsp/__tests__/glmDemos.test.ts.
 */
import {
  applyBaseline,
  epochAverage,
  rejectFromPtp,
  timeExpandedFit,
  type ExpandedFit,
  type ExpandedPredictor,
} from '../../../lib/dsp/glm';
import { gaussian, rng } from '../../../lib/dsp/random';

export interface OverlapShipped {
  subject: number;
  n_samples: number;
  /** [sample, kind]: 1 rare, 2 frequent, 3 response. */
  events: [number, number][];
  ptp_pz: number[];
  ptp_veog: number[];
  osf_set: string;
  osf_fdt: string;
}

export interface OverlapGroupEntry {
  subject: number;
  avg: Record<'rare' | 'frequent' | 'resp', number[]>;
  n: Record<'rare' | 'frequent' | 'resp', number>;
  dec: Record<'rare' | 'frequent' | 'resp', number[]>;
  median_rt_ms: number;
  pct_rejected: number;
}

export interface OverlapMeta {
  sfreq: number;
  scale_uv: number;
  window_s: { stim: [number, number]; resp: [number, number] };
  ptp_step_samples: number;
  group_settings: { reject_pz_uv: number };
  shipped: OverlapShipped[];
  group: OverlapGroupEntry[];
  processing: string;
}

export interface OverlapData {
  meta: OverlapMeta;
  /** Continuous Pz (µV) of each shipped participant. */
  pz: Float64Array[];
}

export function decodeOverlap(meta: OverlapMeta, ints: Int16Array): OverlapData {
  let o = 0;
  const pz = meta.shipped.map((s) => {
    const x = new Float64Array(s.n_samples);
    for (let i = 0; i < s.n_samples; i++) x[i] = ints[o + i] * meta.scale_uv;
    o += s.n_samples;
    return x;
  });
  if (o !== ints.length) throw new Error('overlap data file has an unexpected size');
  return { meta, pz };
}

let cache: Promise<OverlapData> | null = null;
export function loadOverlapData(): Promise<OverlapData> {
  if (!cache) {
    const base = import.meta.env.BASE_URL.replace(/\/$/, '');
    cache = Promise.all([
      fetch(`${base}/data/glm_overlap_p3.json`).then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      }),
      fetch(`${base}/data/glm_overlap_p3.bin`).then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.arrayBuffer();
      }),
    ]).then(([m, b]) => decodeOverlap(m as OverlapMeta, new Int16Array(b)));
    cache.catch(() => (cache = null));
  }
  return cache;
}

export interface OverlapSettings {
  rejectPz: number;
  /** null = do not use the VEOG channel for rejection. */
  rejectVeog: number | null;
}

export interface OverlapResult {
  avg: Record<'rare' | 'frequent' | 'resp', Float64Array>;
  n: Record<'rare' | 'frequent' | 'resp', number>;
  dec: Record<'rare' | 'frequent' | 'resp', Float64Array>;
  stimTimes: Float64Array;
  respTimes: Float64Array;
  pctRejected: number;
  varianceInflation: number[];
  fit: ExpandedFit;
  predictors: ExpandedPredictor[];
  reject: Uint8Array;
}

export function overlapPredictors(meta: OverlapMeta, s: OverlapShipped): ExpandedPredictor[] {
  const on = (k: number) => s.events.filter((e) => e[1] === k).map((e) => e[0]);
  const W = meta.window_s;
  return [
    { name: 'rare', onsets: on(1), tmin: W.stim[0], tmax: W.stim[1] },
    { name: 'frequent', onsets: on(2), tmin: W.stim[0], tmax: W.stim[1] },
    { name: 'resp', onsets: on(3), tmin: W.resp[0], tmax: W.resp[1] },
  ];
}

/** Averages and deconvolved responses of one shipped participant, as make_overlap_data.py
 * (averages: stimulus-locked baselined −200..0 ms, response-locked not baselined; deconvolved
 * responses as linear_regression_raw returns them, not baselined). */
export function analyseSubject(d: OverlapData, i: number, st: OverlapSettings): OverlapResult {
  const { meta } = d;
  const s = meta.shipped[i];
  const y = d.pz[i];
  const step = meta.ptp_step_samples;
  const ptp = st.rejectVeog === null ? [s.ptp_pz] : [s.ptp_pz, s.ptp_veog];
  const thr = st.rejectVeog === null ? [st.rejectPz] : [st.rejectPz, st.rejectVeog];
  const reject = rejectFromPtp(ptp, thr, step, y.length);
  const predictors = overlapPredictors(meta, s);
  const fit = timeExpandedFit([y], meta.sfreq, predictors, { reject, diagnostics: true });
  const W = meta.window_s;
  const avgOf = (q: number, win: [number, number], baseline: [number, number] | null) =>
    epochAverage(y, predictors[q].onsets, meta.sfreq, win[0], win[1], { reject, baseline });
  const ar = avgOf(0, W.stim, [-0.2, 0]);
  const af = avgOf(1, W.stim, [-0.2, 0]);
  const ap = avgOf(2, W.resp, null);
  let nRej = 0;
  for (let k = 0; k < reject.length; k++) nRej += reject[k];
  return {
    avg: { rare: ar.mean, frequent: af.mean, resp: ap.mean },
    n: { rare: ar.n, frequent: af.n, resp: ap.n },
    dec: { rare: fit.betas[0][0], frequent: fit.betas[1][0], resp: fit.betas[2][0] },
    stimTimes: ar.times,
    respTimes: ap.times,
    pctRejected: (100 * nRej) / reject.length,
    varianceInflation: fit.varianceInflation ?? [],
    fit,
    predictors,
    reject,
  };
}

/** Baseline-corrected copy (seconds, inclusive). */
export function baselined(x: ArrayLike<number>, times: ArrayLike<number>, win: [number, number]): Float64Array {
  return applyBaseline(Float64Array.from(x), times, win);
}

/* ---------------------------------------------------------------------------------------------
 * Simulation of overlapping responses
 * ------------------------------------------------------------------------------------------- */

/** The true response: P1, N1 and a broad positivity, 0–800 ms (µV). */
export function trueResponse(t: number): number {
  const g = (mu: number, sd: number, a: number) => a * Math.exp(-((t - mu) ** 2) / (2 * sd * sd));
  if (t < 0) return 0;
  return g(0.1, 0.02, 2) + g(0.17, 0.03, -4) + g(0.38, 0.1, 6) - g(0.65, 0.12, 1.5) * (t > 0.3 ? 1 : 0);
}

export interface SimSettings {
  soaMs: number; // mean SOA
  jitterMs: number; // SOA uniform in [soa - jitter/2, soa + jitter/2]
  noiseUv: number; // SD of white + pink-ish noise
  nEvents: number;
  seed: number;
}

export interface SimResult {
  sfreq: number;
  y: Float64Array;
  onsets: number[];
  truth: Float64Array;
  times: Float64Array;
  avg: Float64Array;
  dec: Float64Array;
  singular: boolean;
  varianceInflation: number;
  rmsAvg: number;
  rmsDec: number;
}

export const SIM_SF = 100;
export const SIM_WIN: [number, number] = [-0.2, 0.8];

export function simulateOverlap(st: SimSettings, baseline: boolean): SimResult {
  const sf = SIM_SF;
  const r = rng(st.seed);
  const randn = gaussian(r);
  const onsets: number[] = [];
  let s = Math.round(1.0 * sf);
  for (let e = 0; e < st.nEvents; e++) {
    onsets.push(s);
    const soa = st.soaMs + (r() - 0.5) * st.jitterMs;
    s += Math.max(1, Math.round((soa / 1000) * sf));
  }
  const n = s + Math.round(1.0 * sf);
  const a = Math.round(SIM_WIN[0] * sf);
  const L = Math.round(SIM_WIN[1] * sf) - a + 1;
  const times = Float64Array.from({ length: L }, (_, k) => (a + k) / sf);
  const truth = Float64Array.from(times, trueResponse);
  const y = new Float64Array(n);
  for (const o of onsets) for (let k = 0; k < L; k++) if (o + a + k >= 0 && o + a + k < n) y[o + a + k] += truth[k];
  // noise: white plus a slow AR(1) component, both scaled to noiseUv in total
  let ar = 0;
  for (let i = 0; i < n; i++) {
    ar = 0.95 * ar + Math.sqrt(1 - 0.95 * 0.95) * randn();
    y[i] += st.noiseUv * (0.6 * randn() + 0.8 * ar);
  }
  const avg = epochAverage(y, onsets, sf, SIM_WIN[0], SIM_WIN[1]).mean;
  const fit = timeExpandedFit([y], sf, [{ name: 'stim', onsets, tmin: SIM_WIN[0], tmax: SIM_WIN[1] }], { diagnostics: true });
  const dec = fit.betas[0][0];
  const bl: [number, number] = [-0.2, 0];
  const avgB = baseline ? applyBaseline(Float64Array.from(avg), times, bl) : avg;
  const decB = baseline && !fit.singular ? applyBaseline(Float64Array.from(dec), times, bl) : dec;
  const rms = (x: Float64Array) => {
    let q = 0;
    for (let k = 0; k < L; k++) q += (x[k] - truth[k]) ** 2;
    return Math.sqrt(q / L);
  };
  return {
    sfreq: sf,
    y,
    onsets,
    truth,
    times,
    avg: avgB,
    dec: decB,
    singular: fit.singular,
    varianceInflation: fit.varianceInflation?.[0] ?? NaN,
    rmsAvg: rms(avgB),
    rmsDec: fit.singular ? NaN : rms(decB),
  };
}
