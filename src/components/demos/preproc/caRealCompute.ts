/**
 * The computations of CARealData (rejection, regression, ICA and ASR on 150 s of ERP CORE data:
 * seconds each on a phone), run in a Web Worker (caReal.worker.ts) that also loads the data.
 */
import { asrCalibrate, asrProcess, corr, eogRegressionApply, eogRegressionFit, peakToPeak } from '../../../lib/dsp/artifactCorrection';
import { applyRealIca, loadReal, loadRealIca, lowpass, meanTrials, realEpochs, sme, windowMeans, type RealData, type RealIca } from './acReal';
import { cleanCalibration } from './caStrategies';

export const KS = [5, 10, 20, 30];

export interface Row {
  nRare: number;
  nFreq: number;
  p3: number;
  smeRare: number;
  r: number;
  fp: number[];
  pz: number[];
}

function score(data: RealData, X: Float64Array[], keep: boolean[]): Row {
  const sf = data.sfreq;
  const ep = realEpochs([...X, data.veog], data.stim.map((s) => s.sample), sf);
  const iPz = data.channels.indexOf('Pz');
  const iFp = data.channels.indexOf('FP1');
  const rare = data.stim.map((s, i) => keep[i] && s.type === 'rare');
  const freq = data.stim.map((s, i) => keep[i] && s.type === 'frequent');
  const pz = windowMeans(ep, iPz, sf);
  const r = sme(pz.filter((_, i) => rare[i]));
  const f = sme(pz.filter((_, i) => freq[i]));
  const a: number[] = [];
  const b: number[] = [];
  ep.forEach((tr, i) => {
    if (!keep[i]) return;
    a.push(...tr[iFp]);
    b.push(...tr[X.length]);
  });
  return {
    nRare: r.n,
    nFreq: f.n,
    p3: r.mean - f.mean,
    smeRare: r.sme,
    r: corr(a, b),
    fp: Array.from(lowpass(meanTrials(ep, iFp, rare), sf)),
    pz: Array.from(lowpass(meanTrials(ep, iPz, rare), sf)),
  };
}


let base: Promise<{ data: RealData; ica: RealIca; ptp: number[]; fixed: Record<string, Row> }> | null = null;
let cal: { data: Float64Array[]; seconds: number } | null = null;

function loadBase() {
  base ??= Promise.all([loadReal(), loadRealIca()]).then(([data, ica]) => {
    const all = data.stim.map(() => true);
    const ep = realEpochs([...data.eeg, data.veog, data.heog], data.stim.map((s) => s.sample), data.sfreq);
    const ptp = ep.map((tr) => Math.max(...tr.map((x) => peakToPeak(x))));
    const eog = [data.veog, data.heog];
    const regd = eogRegressionApply(eogRegressionFit([{ eeg: data.eeg, eog }]), data.eeg, eog);
    const icad = applyRealIca(ica, data.eeg, ica.exclude);
    return { data, ica, ptp, fixed: { none: score(data, data.eeg, all), regress: score(data, regd, all), ica: score(data, icad, all) } };
  });
  return base;
}

export type CaRealRequest = { kind: 'base' } | { kind: 'reject'; uv: number } | { kind: 'asr'; i: number };

/** In the worker: the fixed rows, the rejection row for a threshold, or the ASR row for cutoff KS[i]. */
export async function caReal(q: CaRealRequest) {
  const b = await loadBase();
  const { data } = b;
  if (q.kind === 'base') return { sfreq: data.sfreq, ica: { exclude: b.ica.exclude, n_components: b.ica.n_components }, fixed: b.fixed };
  if (q.kind === 'reject') return score(data, data.eeg, b.ptp.map((v) => v <= q.uv));
  cal ??= cleanCalibration(data.eeg, data.sfreq);
  const out = asrProcess(data.eeg, data.sfreq, asrCalibrate(cal.data, data.sfreq, KS[q.i]));
  return { ...score(data, out.Y, data.stim.map(() => true)), seconds: cal.seconds, fraction: out.fractionModified };
}
