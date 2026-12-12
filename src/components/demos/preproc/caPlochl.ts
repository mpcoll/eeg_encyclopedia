/**
 * CAClassicPlochl's computation: the simulation, EOG regression, ICA and the share of each artifact
 * left. ICA takes seconds on a phone, so this runs in a Web Worker (caPlochl.worker.ts), which
 * refits ICA only when the simulated data change.
 */
import { eogRegressionApply, eogRegressionFit, icaRemove } from '../../../lib/dsp/artifactCorrection';
import { rng } from '../../../lib/dsp/random';
import { AC_CHANNELS, DEFAULT_SIM, PATTERNS, simulate, type Sim } from './acSim';
import { fitIca, type IcaResult } from './caStrategies';

export type PlochlReg = 'veog' | 'both';

/** Signed share of an artifact left at one channel: sum(d·a) / sum(a²) over samples with |a| > 5 µV. */
function shareLeft(d: Float64Array, a: ArrayLike<number>): number {
  let num = 0;
  let den = 0;
  for (let t = 0; t < d.length; t++)
    if (Math.abs(a[t]) > 5) {
      num += d[t] * a[t];
      den += a[t] * a[t];
    }
  return den ? num / den : NaN;
}

function compute(s: Sim, icaFit: IcaResult, r: PlochlReg, ch: string, thr: number) {
  const eog = r === 'veog' ? [s.eog[0]] : s.eog;
  const coef = eogRegressionFit([{ eeg: s.eeg, eog }]);
  const regd = eogRegressionApply(coef, s.eeg, eog);
  const exclude = icaFit.rV.map((_, k) => k).filter((k) => icaFit.rV[k] > thr || icaFit.rH[k] > thr);
  const icad = icaRemove(icaFit.ica, s.eeg, exclude);
  const c = AC_CHANNELS.indexOf(ch);
  const diff = (y: Float64Array) => {
    const d = Float64Array.from(y, (v, t) => v - s.truth[c][t]);
    let m = 0;
    let k = 0;
    for (let t = 0; t < d.length; t++)
      if (!s.artifactMask[t]) {
        m += d[t];
        k++;
      }
    m /= k || 1;
    return d.map((v) => v - m);
  };
  const aBlink = Float64Array.from(s.artifacts.blink, (v) => PATTERNS.blink[c] * v);
  const aSacc = Float64Array.from(s.artifacts.vsac, (v) => PATTERNS.vsac[c] * v);
  const dReg = diff(regd[c]);
  const dIca = diff(icad[c]);
  // scatter: samples dominated by one source
  const rand = rng(7);
  const blinkDots: { x: number; y: number }[] = [];
  const saccDots: { x: number; y: number }[] = [];
  for (let t = 0; t < s.n; t++) {
    const b = s.artifacts.blink[t];
    const v = s.artifacts.vsac[t];
    const y = s.eeg[c][t] - s.truth[c][t];
    if (Math.abs(b) > 20 && Math.abs(v) < 1 && rand() < 0.05) blinkDots.push({ x: s.eog[0][t], y });
    else if (Math.abs(v) > 20 && Math.abs(b) < 1 && rand() < 0.5) saccDots.push({ x: s.eog[0][t], y });
  }
  return {
    coef: coef[c][0],
    exclude,
    reg: { blink: shareLeft(dReg, aBlink), sacc: shareLeft(dReg, aSacc) },
    ica: { blink: shareLeft(dIca, aBlink), sacc: shareLeft(dIca, aSacc) },
    blinkDots: blinkDots.slice(0, 250),
    saccDots: saccDots.slice(0, 250),
    c,
  };
}

export interface PlochlRequest {
  blinkRate: number;
  saccadeRate: number;
  reg: PlochlReg;
  chName: 'Fz' | 'Cz';
  icaThresh: number;
}

let fitted: { key: string; sim: Sim; ica: IcaResult } | null = null;

export function caPlochl(q: PlochlRequest) {
  const key = JSON.stringify([q.blinkRate, q.saccadeRate]);
  if (fitted?.key !== key) {
    const sim = simulate({ ...DEFAULT_SIM, blinkRate: q.blinkRate, saccadeRate: q.saccadeRate, stimBlinks: 0, muscleRate: 0, leak: 0 });
    fitted = { key, sim, ica: fitIca(sim, 0.5, 1) };
  }
  return { ...compute(fitted.sim, fitted.ica, q.reg, q.chName, q.icaThresh), q };
}
export type PlochlResult = ReturnType<typeof caPlochl>;
