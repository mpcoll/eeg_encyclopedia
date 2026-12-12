/**
 * Three ways of estimating EOG propagation factors from the trials of an experiment, after
 * Gratton, Coles & Donchin (1983): (A) one factor per channel from the raw trials; (B) one factor
 * after the average ERP has been subtracted from every trial (EEG and EOG), so that
 * stimulus-locked activity does not bias it; (C) as B, with separate factors for blinks and for
 * eye movements. Only VEOG is used (vertical artifacts); simulated data from acSim.ts.
 */
import { AC_CHANNELS, DEFAULT_SIM, average, epochs, rms, simulate, type Sim } from './acSim';

export type GrattonMethod = 'raw' | 'erpRemoved' | 'separate';
export const GRATTON_CHANNELS = ['Fp1', 'Fz', 'Cz', 'Pz'];
/** VEOG above this (µV, epoch baseline removed) counts as blink. */
export const BLINK_THRESHOLD = 80;

export interface GrattonFit {
  method: GrattonMethod;
  /** Factor per channel (all AC_CHANNELS): one value, or [blink, saccade]. */
  bBlink: number[];
  bSacc: number[];
  erp: Float64Array[];
  erpErr: Record<string, number>;
}

function demeanInPlace(x: Float64Array) {
  let m = 0;
  for (let i = 0; i < x.length; i++) m += x[i];
  m /= x.length;
  for (let i = 0; i < x.length; i++) x[i] -= m;
}

export function grattonFits(sim: Sim): { fits: GrattonFit[]; truthErp: Float64Array[]; nBlinkSamples: number } {
  const C = AC_CHANNELS.length;
  const X = [...sim.eeg, sim.eog[0]];
  const ep = epochs(X, sim.events, sim.sfreq, true); // trials × (C+1) × time
  const len = ep[0][0].length;
  const truthErp = average(epochs(sim.truth, sim.events));
  // blink samples: from the baseline-corrected VEOG of each trial
  // blink samples: VEOG above the threshold, extended by 250 ms on each side to include the blink's rise and fall
  const dil = Math.round(0.25 * sim.sfreq);
  const blinkMask = ep.map((tr) => {
    const m = new Uint8Array(len);
    tr[C].forEach((v, j) => {
      if (v > BLINK_THRESHOLD) for (let k = Math.max(0, j - dil); k <= Math.min(len - 1, j + dil); k++) m[k] = 1;
    });
    return m;
  });
  const nBlinkSamples = blinkMask.reduce((s, m) => s + m.reduce((a, b) => a + b, 0), 0);

  const avg = average(ep);
  const residual = ep.map((tr) => tr.map((row, c) => Float64Array.from(row, (v, j) => v - avg[c][j])));

  const fit = (trials: Float64Array[][], mask?: (i: number, j: number) => boolean) => {
    const b = new Array<number>(C).fill(0);
    const num = new Array<number>(C).fill(0);
    let den = 0;
    trials.forEach((tr, i) => {
      const v = Float64Array.from(tr[C]);
      demeanInPlace(v);
      const rows = tr.slice(0, C).map((r) => {
        const x = Float64Array.from(r);
        demeanInPlace(x);
        return x;
      });
      for (let j = 0; j < len; j++) {
        if (mask && !mask(i, j)) continue;
        den += v[j] * v[j];
        for (let c = 0; c < C; c++) num[c] += rows[c][j] * v[j];
      }
    });
    for (let c = 0; c < C; c++) b[c] = num[c] / (den || 1);
    return b;
  };

  const correct = (bB: number[], bS: number[], separate: boolean) => {
    const corrected = ep.map((tr, i) => {
      const v = Float64Array.from(tr[C]);
      demeanInPlace(v);
      return tr.slice(0, C).map((row, c) =>
        Float64Array.from(row, (x, j) => x - (separate && !blinkMask[i][j] ? bS[c] : bB[c]) * v[j]),
      );
    });
    // re-apply the baseline
    const nb = Math.round(0.2 * sim.sfreq);
    for (const tr of corrected)
      for (const row of tr) {
        let m = 0;
        for (let j = 0; j < nb; j++) m += row[j];
        m /= nb;
        for (let j = 0; j < len; j++) row[j] -= m;
      }
    return average(corrected);
  };

  const errs = (erp: Float64Array[]) =>
    Object.fromEntries(GRATTON_CHANNELS.map((ch) => {
      const c = AC_CHANNELS.indexOf(ch);
      return [ch, rms(erp[c].map((v, j) => v - truthErp[c][j]))];
    }));

  const bRaw = fit(ep);
  const bRes = fit(residual);
  const bBlink = fit(residual, (i, j) => blinkMask[i][j] === 1);
  const bSacc = fit(residual, (i, j) => blinkMask[i][j] === 0);
  const eA = correct(bRaw, bRaw, false);
  const eB = correct(bRes, bRes, false);
  const eC = correct(bBlink, bSacc, true);
  return {
    fits: [
      { method: 'raw', bBlink: bRaw, bSacc: bRaw, erp: eA, erpErr: errs(eA) },
      { method: 'erpRemoved', bBlink: bRes, bSacc: bRes, erp: eB, erpErr: errs(eB) },
      { method: 'separate', bBlink, bSacc, erp: eC, erpErr: errs(eC) },
    ],
    truthErp,
    nBlinkSamples,
  };
}

export interface GrattonDemoRequest {
  leak: number;
  blinkRate: number;
  stimBlinks: number;
  saccadeRate: number;
}

/** What ACClassicGratton shows (run in acGratton.worker.ts: the simulation takes seconds on a phone). */
export function grattonDemo(q: GrattonDemoRequest) {
  const sim = simulate({ ...DEFAULT_SIM, ...q, muscleRate: 0 });
  const g = grattonFits(sim);
  const raw = average(epochs(sim.eeg, sim.events));
  return { nEvents: sim.events.length, sfreq: sim.sfreq, ...g, raw };
}
export type GrattonDemo = ReturnType<typeof grattonDemo>;
