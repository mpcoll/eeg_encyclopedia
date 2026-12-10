/**
 * Alpha-band connectivity between the 8 electrodes of the EEGBCI resting-state excerpt
 * (public/data/eegbci_rest.*: 20 participants, 60 s eyes open and 60 s eyes closed, average
 * reference over 64 electrodes, 0.5 Hz high-pass), computed in the browser with
 * src/lib/dsp/connectivity.ts as mne-connectivity would: 37 non-overlapping epochs of 256 samples
 * (1.6 s), multitaper with 2 Hz bandwidth, bins 8 ≤ f < 13 Hz averaged.
 */
import { loadEegbciRest, type RestCondition } from '../../../lib/data/eegbciRest';
import { allPairs, multitaperCoefs, pairSpectra, connFromPair, type ConnMethod } from '../../../lib/dsp/connectivity';

export const REST = { epochLen: 256, bandwidth: 2, band: [8, 13] as [number, number] };
export const REST_METHODS: ConnMethod[] = ['coh', 'imcoh', 'plv', 'pli', 'wpli', 'wpli2_debiased'];

export interface RestConn {
  channels: string[];
  subjects: number[];
  pairs: [number, number][];
  nEpochs: number;
  freqs: number[];
  /** values[cond][method][subject][pair] (imcoh signed). */
  values: Record<RestCondition, Record<string, Float64Array[]>>;
  /** Mean phase of coherency (radians) per subject and pair. */
  phase: Record<RestCondition, Float64Array[]>;
  /** Mean alpha power per subject and channel (µV²/Hz, relative units from the tapered spectra). */
  power: Record<RestCondition, Float64Array[]>;
}

let cache: Promise<RestConn> | null = null;

export function loadRestConn(): Promise<RestConn> {
  if (cache) return cache;
  cache = loadEegbciRest().then(({ meta, data }) => {
    const { epochLen } = REST;
    const channels = meta.channels;
    const nCh = channels.length;
    const nE = Math.floor(meta.n_times / epochLen);
    const pairs = allPairs(nCh);
    const values = {} as RestConn['values'];
    const phase = {} as RestConn['phase'];
    const power = {} as RestConn['power'];
    let freqs: number[] = [];
    for (const cond of meta.conditions) {
      values[cond] = {};
      for (const m of REST_METHODS) values[cond][m] = [];
      phase[cond] = [];
      power[cond] = [];
      data[cond].forEach((rec) => {
        const epochs = Array.from({ length: nE }, (_, e) => channels.map((ch) => rec[ch].subarray(e * epochLen, (e + 1) * epochLen)));
        const coefs = multitaperCoefs(epochs, meta.sfreq, { fmin: 4, fmax: 30, bandwidth: REST.bandwidth });
        freqs = coefs.freqs;
        const bins = coefs.freqs.map((f, i) => (f >= REST.band[0] && f < REST.band[1] ? i : -1)).filter((i) => i >= 0);
        const vals: Record<string, Float64Array> = {};
        for (const m of REST_METHODS) vals[m] = new Float64Array(pairs.length);
        const ph = new Float64Array(pairs.length);
        const pw = new Float64Array(nCh);
        pairs.forEach(([i, j], k) => {
          const p = pairSpectra(coefs, i, j);
          for (const m of REST_METHODS) {
            const v = connFromPair(p, m);
            let s = 0;
            for (const b of bins) s += v[b];
            vals[m][k] = s / bins.length;
          }
          // mean phase of coherency over the band
          let re = 0;
          let im = 0;
          for (const b of bins)
            for (let e = 0; e < nE; e++) {
              re += p.sxyRe[e * p.nFreqs + b];
              im += p.sxyIm[e * p.nFreqs + b];
            }
          ph[k] = Math.atan2(im, re);
        });
        for (let c = 0; c < nCh; c++) {
          const p = pairSpectra(coefs, c, c);
          let s = 0;
          for (const b of bins) for (let e = 0; e < nE; e++) s += p.sxx[e * p.nFreqs + b];
          pw[c] = s / (bins.length * nE);
        }
        for (const m of REST_METHODS) values[cond][m].push(vals[m]);
        phase[cond].push(ph);
        power[cond].push(pw);
      });
    }
    return { channels, subjects: meta.subjects, pairs, nEpochs: nE, freqs, values, phase, power };
  });
  cache.catch(() => (cache = null));
  return cache;
}

/** Mean over participants of one method, per pair (|imcoh| averaged when abs is true). */
export function groupMean(r: RestConn, cond: RestCondition, method: ConnMethod, abs = false): Float64Array {
  const rows = r.values[cond][method];
  const out = new Float64Array(r.pairs.length);
  for (const row of rows) for (let k = 0; k < out.length; k++) out[k] += (abs ? Math.abs(row[k]) : row[k]) / rows.length;
  return out;
}
