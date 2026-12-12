/**
 * The artifact strategies of the comparison page, applied to one simulated recording (acSim.ts):
 * none, trial rejection, EOG regression, ICA and ASR. Each returns cleaned continuous data (or,
 * for rejection, the trials kept), from which the metrics against the known brain signal are
 * computed.
 */
import {
  asrCalibrate,
  asrProcess,
  corr,
  eogRegressionApply,
  eogRegressionFit,
  fastica,
  icaRemove,
  icaSources,
  peakToPeak,
  type IcaFit,
} from '../../../lib/dsp/artifactCorrection';
import { rng } from '../../../lib/dsp/random';
import { AC_CHANNELS, AC_TMIN, DEFAULT_SIM, average, epochs, rms, simulate, type Sim } from './acSim';

export type StrategyId = 'none' | 'reject' | 'regress' | 'ica' | 'asr';
export const STRATEGIES: { id: StrategyId; label: string; color: string }[] = [
  { id: 'none', label: 'None', color: 'var(--text-muted)' },
  { id: 'reject', label: 'Rejection', color: 'var(--c-pitfall)' },
  { id: 'regress', label: 'Regression', color: 'var(--c-decide)' },
  { id: 'ica', label: 'ICA', color: 'var(--accent)' },
  { id: 'asr', label: 'ASR', color: 'var(--c-choose)' },
];

export interface IcaResult {
  ica: IcaFit;
  /** |r| of each component with VEOG and HEOG. */
  rV: number[];
  rH: number[];
  exclude: number[];
}

/** Fit ICA on the EEG channels and mark components correlating with an EOG channel above `thresh`. */
export function fitIca(sim: Sim, thresh: number, seed = 1): IcaResult {
  // fit on every fourth sample (3840 samples for 19 channels) to keep it fast in the browser
  const X = sim.eeg.map((r) => r.filter((_, i) => i % 4 === 0));
  const ica = fastica(X, rng(seed), 150);
  const S = icaSources(ica, sim.eeg);
  const rV = S.map((s) => Math.abs(corr(s, sim.eog[0])));
  const rH = S.map((s) => Math.abs(corr(s, sim.eog[1])));
  const exclude = S.map((_, k) => k).filter((k) => rV[k] > thresh || rH[k] > thresh);
  return { ica, rV, rH, exclude };
}

/**
 * Pick calibration data for ASR automatically: 1 s windows in which no channel's RMS is more than
 * 2 robust SDs above that channel's median window RMS (a simplified version of clean_windows).
 */
export function cleanCalibration(X: Float64Array[], sfreq: number): { data: Float64Array[]; seconds: number } {
  const N = Math.round(sfreq);
  const nWin = Math.floor(X[0].length / N);
  const z = Array.from({ length: nWin }, () => -Infinity);
  for (const row of X) {
    const r = Array.from({ length: nWin }, (_, w) => rms(row.subarray(w * N, (w + 1) * N)));
    const s = r.slice().sort((a, b) => a - b);
    const med = s[s.length >> 1];
    const mad = 1.4826 * r.map((v) => Math.abs(v - med)).sort((a, b) => a - b)[r.length >> 1];
    r.forEach((v, w) => (z[w] = Math.max(z[w], (v - med) / (mad || 1))));
  }
  const keep = z.map((v, w) => [v, w] as const).filter(([v]) => v < 2).map(([, w]) => w);
  const data = X.map((row) => {
    const out = new Float64Array(keep.length * N);
    keep.forEach((w, k) => out.set(row.subarray(w * N, (w + 1) * N), k * N));
    return out;
  });
  return { data, seconds: keep.length };
}

export interface StrategyOutput {
  id: StrategyId;
  /** Cleaned continuous EEG (rejection: the recorded EEG). */
  data: Float64Array[];
  /** Trials kept. */
  keep: boolean[];
  erp: Float64Array[];
}

export interface Metrics {
  kept: number;
  /** RMS error of the ERP against the true ERP (average over all trials of the brain signal), µV. */
  erpErr: Record<string, number>;
  /** Mean amplitude 200–300 ms at Fp1 (the frontal N2), µV. */
  n2: number;
  /** RMS (cleaned − truth) over samples without artifacts, mean over channels, µV. */
  distortion: number;
  /** RMS (cleaned − truth) over samples with artifacts, mean over channels, µV. */
  residual: number;
}

export interface StrategyOptions {
  rejectUv: number;
  icaThresh: number;
  asrCutoff: number;
}

export function runStrategies(sim: Sim, ica: IcaResult, o: StrategyOptions): { outputs: StrategyOutput[]; truthErp: Float64Array[]; asrSeconds: number } {
  const nTr = sim.events.length;
  const all = Array(nTr).fill(true);
  const truthErp = average(epochs(sim.truth, sim.events));

  const epRaw = epochs(sim.eeg, sim.events);
  const keepReject = epRaw.map((ep) => ep.every((ch) => peakToPeak(ch) <= o.rejectUv));

  const coef = eogRegressionFit([{ eeg: sim.eeg, eog: sim.eog }]);
  const regressed = eogRegressionApply(coef, sim.eeg, sim.eog);

  const icaClean = icaRemove(ica.ica, sim.eeg, ica.exclude);

  const cal = cleanCalibration(sim.eeg, sim.sfreq);
  const state = asrCalibrate(cal.data, sim.sfreq, o.asrCutoff);
  const asr = asrProcess(sim.eeg, sim.sfreq, state).Y;

  const mk = (id: StrategyId, data: Float64Array[], keep: boolean[]): StrategyOutput => ({ id, data, keep, erp: average(id === 'reject' || id === 'none' ? epRaw : epochs(data, sim.events), keep) });
  return {
    outputs: [mk('none', sim.eeg, all), mk('reject', sim.eeg, keepReject), mk('regress', regressed, all), mk('ica', icaClean, all), mk('asr', asr, all)],
    truthErp,
    asrSeconds: cal.seconds,
  };
}

const METRIC_CHANNELS = ['Fp1', 'Fz', 'Pz'];

export function metrics(sim: Sim, out: StrategyOutput, truthErp: Float64Array[]): Metrics {
  const erpErr: Record<string, number> = {};
  for (const ch of METRIC_CHANNELS) {
    const c = AC_CHANNELS.indexOf(ch);
    erpErr[ch] = rms(out.erp[c].map((v, j) => v - truthErp[c][j]));
  }
  const iFz = AC_CHANNELS.indexOf('Fp1');
  const j0 = Math.round((0.2 - AC_TMIN) * sim.sfreq);
  const j1 = Math.round((0.3 - AC_TMIN) * sim.sfreq);
  let n2 = 0;
  for (let j = j0; j <= j1; j++) n2 += out.erp[iFz][j];
  n2 /= j1 - j0 + 1;
  let distortion = 0;
  let residual = 0;
  // rejection: residual artifact only inside the epochs that were kept
  let mask: Uint8Array = sim.artifactMask;
  if (out.id === 'reject') {
    const inKept = new Uint8Array(sim.n);
    const i0 = Math.round(AC_TMIN * sim.sfreq);
    const len = out.erp[0].length;
    sim.events.forEach((e, k) => {
      if (out.keep[k]) for (let j = 0; j < len; j++) inKept[e + i0 + j] = 1;
    });
    mask = Uint8Array.from(sim.artifactMask, (m, t) => (inKept[t] ? m : 2));
  }
  out.data.forEach((row, c) => {
    const d = row.map((v, t) => v - sim.truth[c][t]);
    // a constant offset (from demeaned EOG or ICA sources) is harmless after baseline correction
    let off = 0;
    let k = 0;
    for (let t = 0; t < d.length; t++)
      if (!sim.artifactMask[t]) {
        off += d[t];
        k++;
      }
    off /= k || 1;
    for (let t = 0; t < d.length; t++) d[t] -= off;
    distortion += rms(d, sim.artifactMask, 0);
    residual += rms(d, mask, 1);
  });
  return { kept: out.keep.filter(Boolean).length, erpErr, n2, distortion: distortion / AC_CHANNELS.length, residual: residual / AC_CHANNELS.length };
}

export function truthN2(sim: Sim, truthErp: Float64Array[]): number {
  const iFz = AC_CHANNELS.indexOf('Fp1');
  const j0 = Math.round((0.2 - AC_TMIN) * sim.sfreq);
  const j1 = Math.round((0.3 - AC_TMIN) * sim.sfreq);
  let s = 0;
  for (let j = j0; j <= j1; j++) s += truthErp[iFz][j];
  return s / (j1 - j0 + 1);
}

/* ---------- CAArena, in a Web Worker (caArena.worker.ts) ---------- */

export const CA_ARENA_KS = [3, 5, 10, 20];

export interface CaArenaRequest {
  seed: number;
  leak: number;
  blinkRate: number;
  muscleRate: number;
  rejectUv: number;
  icaThresh: number;
  kIdx: number;
}

let arenaFit: { key: string; sim: Sim; fit: IcaResult } | null = null;

/** CAArena's simulation and the four strategies' scores. ICA (the slow step) is refitted only when the data change. */
export function caArena(q: CaArenaRequest) {
  const key = JSON.stringify([q.seed, q.leak, q.blinkRate, q.muscleRate]);
  if (arenaFit?.key !== key) {
    const sim = simulate({ ...DEFAULT_SIM, seed: q.seed, leak: q.leak, blinkRate: q.blinkRate, muscleRate: q.muscleRate });
    arenaFit = { key, sim, fit: fitIca(sim, 0.5, 1) };
  }
  const { sim, fit } = arenaFit;
  const exclude = fit.rV.map((_, k) => k).filter((k) => fit.rV[k] > q.icaThresh || fit.rH[k] > q.icaThresh);
  const r = runStrategies(sim, { ...fit, exclude }, { rejectUv: q.rejectUv, icaThresh: q.icaThresh, asrCutoff: CA_ARENA_KS[q.kIdx] });
  return {
    nEvents: sim.events.length,
    sfreq: sim.sfreq,
    truthN2: truthN2(sim, r.truthErp),
    metrics: r.outputs.map((o) => metrics(sim, o, r.truthErp)),
    erps: r.outputs.map((o) => o.erp),
    truthErp: r.truthErp,
    exclude,
    asrSeconds: r.asrSeconds,
  };
}
export type CaArenaResult = ReturnType<typeof caArena>;
