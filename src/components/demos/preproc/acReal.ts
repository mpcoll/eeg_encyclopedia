/**
 * Real data shared by the artifact-correction and compare-artifact-strategies demos: the
 * 'typical' ERP CORE raw excerpt (participant 13, P3 task, 150 s, 256 Hz), prepared as the code
 * panels do: bipolar EOG from the recorded channels (VEOG = VEOG_lower - FP2, HEOG = HEOG_left -
 * HEOG_right), scalp channels re-referenced to the mean of P9/P10, every channel high-passed at
 * 0.1 Hz (4th-order Butterworth, forwards and backwards, as MNE's IIR filter). Stimulus events are
 * shifted 26 ms for the LCD delay, as the authors did.
 */
import { butterSos, iirFilter } from '../../../lib/dsp/filterDesign';
import { ERPCORE_SCALP, eogBipolar, loadErpcoreRaw, rereference } from '../../../lib/data/erpcoreRaw';
import { url } from '../../../lib/paths';

export const REAL_TMIN = -0.2;
export const REAL_TMAX = 0.8;

export interface RealStim {
  sample: number;
  type: 'rare' | 'frequent';
}

export interface RealData {
  sfreq: number;
  /** The 30 scalp channels (ERP CORE spelling: FP1, FP2). */
  channels: string[];
  eeg: Float64Array[];
  /** Bipolar EOG, 0.1 Hz high-passed. */
  veog: Float64Array;
  heog: Float64Array;
  /** VEOG_lower against the P9/P10 reference, 0.1 Hz high-passed. */
  veogLower: Float64Array;
  stim: RealStim[];
  /** Blink peaks (samples), detected by the data export (VEOG below -100 µV). */
  blinks: number[];
  breaks: { start: number; end: number }[];
  n: number;
}

let cache: Promise<RealData> | null = null;

export function highpass(x: ArrayLike<number>, sfreq: number, f = 0.1): Float64Array {
  return iirFilter(butterSos(4, f / (sfreq / 2), 'highpass'), x);
}

export function lowpass(x: ArrayLike<number>, sfreq: number, f = 30): Float64Array {
  return iirFilter(butterSos(4, f / (sfreq / 2), 'lowpass'), x);
}

export function loadReal(): Promise<RealData> {
  if (!cache)
    cache = loadErpcoreRaw('typical').then((raw) => {
      const { meta, data } = raw;
      const sfreq = meta.sfreq;
      const ch = meta.channels;
      const { heog, veog } = eogBipolar(data, ch);
      const ref = rereference(data, ch, 'p9p10');
      const iP9 = ch.indexOf('P9');
      const iP10 = ch.indexOf('P10');
      const iLow = ch.indexOf('VEOG_lower');
      const lower = Float64Array.from(data[iLow], (v, t) => v - (data[iP9][t] + data[iP10][t]) / 2);
      const channels = [...ERPCORE_SCALP];
      const eeg = channels.map((c) => highpass(ref[ch.indexOf(c)], sfreq));
      const shift = Math.round(0.026 * sfreq);
      const stim = meta.events
        .filter((e) => e.type === 'rare' || e.type === 'frequent')
        .map((e) => ({ sample: e.sample + shift, type: e.type as 'rare' | 'frequent' }));
      const notable = meta.notable!;
      return {
        sfreq,
        channels,
        eeg,
        veog: highpass(veog, sfreq),
        heog: highpass(heog, sfreq),
        veogLower: highpass(lower, sfreq),
        stim,
        blinks: notable.blinks_s.map((s) => Math.round(s * sfreq)),
        breaks: notable.breaks.map((b) => ({ start: Math.round(b.start_s * sfreq), end: Math.round(b.end_s * sfreq) })),
        n: meta.n_times,
      };
    });
  return cache;
}

export interface RealIca {
  n_components: number;
  exclude: number[];
  corr_veog: number[];
  corr_heog: number[];
  eog_scores: { VEOG: number[]; HEOG: number[] };
  U: number[][];
  A: number[][];
  mean_uv: number[];
}

let icaCache: Promise<RealIca> | null = null;
/** MNE ICA of the same excerpt (data/scripts/make_artifact_compare_data.py). */
export function loadRealIca(): Promise<RealIca> {
  if (!icaCache)
    icaCache = fetch(url('data/artifact_compare_ica.json')).then((r) => {
      if (!r.ok) throw new Error(`artifact_compare_ica.json: ${r.status}`);
      return r.json();
    });
  return icaCache;
}

/** X - A[:, exclude] @ (U[exclude] @ (X - mean)), as ica.apply(). */
export function applyRealIca(ica: RealIca, X: Float64Array[], exclude: number[]): Float64Array[] {
  const n = X[0].length;
  const C = X.length;
  const out = X.map((r) => Float64Array.from(r));
  for (const k of exclude) {
    const s = new Float64Array(n);
    for (let c = 0; c < C; c++) {
      const w = ica.U[k][c];
      const m = ica.mean_uv[c];
      const x = X[c];
      for (let t = 0; t < n; t++) s[t] += w * (x[t] - m);
    }
    for (let c = 0; c < C; c++) {
      const a = ica.A[c][k];
      const y = out[c];
      for (let t = 0; t < n; t++) y[t] -= a * s[t];
    }
  }
  return out;
}

/** Epochs (trials × channels × time), REAL_TMIN to REAL_TMAX, baseline = pre-stimulus mean. */
export function realEpochs(X: Float64Array[], samples: number[], sfreq: number, baseline = true): Float64Array[][] {
  const i0 = Math.round(REAL_TMIN * sfreq);
  const len = Math.round((REAL_TMAX - REAL_TMIN) * sfreq) + 1;
  return samples.map((e) =>
    X.map((row) => {
      const ep = row.slice(e + i0, e + i0 + len);
      if (baseline) {
        let m = 0;
        for (let j = 0; j < -i0; j++) m += ep[j];
        m /= -i0;
        for (let j = 0; j < len; j++) ep[j] -= m;
      }
      return ep;
    }),
  );
}

/** Mean over the kept trials of one channel. */
export function meanTrials(ep: Float64Array[][], c: number, keep?: boolean[]): Float64Array {
  const len = ep[0][c].length;
  const out = new Float64Array(len);
  let k = 0;
  ep.forEach((tr, i) => {
    if (keep && !keep[i]) return;
    k++;
    for (let j = 0; j < len; j++) out[j] += tr[c][j];
  });
  for (let j = 0; j < len; j++) out[j] /= k || 1;
  return out;
}

/** P3 score: mean amplitude 300-600 ms per trial at channel c. */
export function windowMeans(ep: Float64Array[][], c: number, sfreq: number, t0 = 0.3, t1 = 0.6): number[] {
  const j0 = Math.round((t0 - REAL_TMIN) * sfreq);
  const j1 = Math.round((t1 - REAL_TMIN) * sfreq);
  return ep.map((tr) => {
    let m = 0;
    for (let j = j0; j <= j1; j++) m += tr[c][j];
    return m / (j1 - j0 + 1);
  });
}

/** Mean and standardized measurement error (SD / √N) of a list of single-trial scores. */
export function sme(v: number[]): { mean: number; sme: number; n: number } {
  const n = v.length;
  const m = v.reduce((a, b) => a + b, 0) / (n || 1);
  const sd = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, n - 1));
  return { mean: m, sme: sd / Math.sqrt(n || 1), n };
}
