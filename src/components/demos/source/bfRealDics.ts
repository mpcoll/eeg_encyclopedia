/**
 * BFRealDics's computation: DICS filters and the power change from rest of each participant
 * (unit-noise-gain, common filter, 5% regularization), averaged over the participants chosen. Ten
 * participants' filters take seconds on a phone, so this runs in a Web Worker (bfRealDics.worker.ts),
 * which loads the cross-spectra and the leadfield and keeps each participant's map.
 */
import { loadLeadfieldFixed, pickMontage } from '../../../lib/data/sourceModel';
import { loadEegbciCsd, type CsdBand, type CsdTask } from '../../../lib/data/eegbciCsd';
import { dicsContrast } from '../../../lib/dsp/beamformer';

export interface BfRealDicsRequest {
  /** 0 = all ten. */
  subject: number;
  task: CsdTask;
  hand: 'left' | 'right';
  band: CsdBand;
}

let gainP: ReturnType<typeof loadGain> | null = null;
const cache = new Map<string, Float64Array>();

async function loadGain() {
  const csd = await loadEegbciCsd();
  const lf = pickMontage(await loadLeadfieldFixed(), csd.meta.channels);
  return { csd, gain: { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc } };
}

/** Percent change of band power from rest at every source, and the source of the largest decrease. */
export async function bfRealDics(q: BfRealDicsRequest) {
  gainP ??= loadGain();
  const { csd, gain } = await gainP;
  const { subject, task, hand, band } = q;
  const subjects = subject ? [subject] : csd.meta.subjects;
  const acc = new Float64Array(gain.nSrc);
  for (const s of subjects) {
    const key = `${s}/${task}/${hand}/${band}`;
    let lr = cache.get(key);
    if (!lr) {
      lr = dicsContrast(gain, csd.get(s, task, hand, band), csd.get(s, task, 'rest', band), { reg: 0.05 }).logRatio;
      cache.set(key, lr);
    }
    for (let j = 0; j < acc.length; j++) acc[j] += lr[j] / subjects.length;
  }
  const pct = new Float32Array(acc.length);
  let k = 0;
  for (let j = 0; j < acc.length; j++) {
    pct[j] = 100 * (Math.pow(10, acc[j]) - 1);
    if (pct[j] < pct[k]) k = j;
  }
  return { pct, k };
}
export type BfRealDicsResult = Awaited<ReturnType<typeof bfRealDics>>;
