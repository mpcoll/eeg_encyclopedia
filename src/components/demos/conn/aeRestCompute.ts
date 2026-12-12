/**
 * The group envelope-correlation matrices of AERest (EEGBCI resting state, 20 participants, 8
 * electrodes): pure computation, run in a Web Worker (aeRest.worker.ts), which also loads the data.
 */
import type { EegbciRestData, RestCondition } from '../../../lib/data/eegbciRest';
import { aecMatrix, bandAnalytic } from '../../../lib/dsp/envelope';

export type AEBand = 'theta' | 'alpha' | 'beta';
export const AE_BANDS: Record<AEBand, [number, number]> = { theta: [4, 8], alpha: [8, 13], beta: [13, 30] };
export interface AERestResult {
  plain: Float64Array;
  orth: Float64Array;
  /** Mean AEC between different electrodes of two different participants: no coupling possible. */
  chancePlain: number;
  chanceOrth: number;
}

export function aeRestCompute(d: EegbciRestData, cond: RestCondition, band: AEBand): AERestResult {
  const ch = d.meta.channels;
  const n = ch.length;
  const plain = new Float64Array(n * n);
  const orth = new Float64Array(n * n);
  const subs = d.data[cond];
  const S = subs.length;
  const sigs = subs.map((rec) => ch.map((c) => bandAnalytic(rec[c], d.meta.sfreq, AE_BANDS[band][0], AE_BANDS[band][1])));
  let chancePlain = 0;
  let chanceOrth = 0;
  sigs.forEach((sig, s) => {
    const p = aecMatrix(sig);
    const o = aecMatrix(sig, { orthogonalize: 'pairwise' });
    for (let k = 0; k < n * n; k++) {
      plain[k] += p[k] / S;
      orth[k] += o[k] / S;
    }
    // Chance: electrode i of this participant with electrode j (j != i) of the next participant.
    const pair = [...sig, ...sigs[(s + 1) % S]];
    const pp = aecMatrix(pair);
    const po = aecMatrix(pair, { orthogonalize: 'pairwise' });
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++)
        if (i !== j) {
          chancePlain += pp[i * 2 * n + n + j] / (S * n * (n - 1));
          chanceOrth += po[i * 2 * n + n + j] / (S * n * (n - 1));
        }
  });
  return { plain, orth, chancePlain, chanceOrth };
}
