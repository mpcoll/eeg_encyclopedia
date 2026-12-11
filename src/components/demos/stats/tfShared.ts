/**
 * Shared data for the statistics demos built on ERP CORE per-participant averages (tfce and
 * compare-corrections pages): each participant's difference wave at the 28 scalp channels, the
 * channel adjacency MNE finds for them, and a display order of the channels from front to back.
 */
import { loadErpcoreAverages, type ErpcoreParadigm } from '../../../lib/data/erpcore';
import { ERPCORE_ADJ_CHANNELS, ERPCORE_NEIGHBORS } from '../../../lib/data/erpcoreAdjacency';

export type StParadigm = 'n170' | 'n400' | 'p3' | 'mmn';

export const ST_PARADIGMS: { value: StParadigm; label: string; contrast: string; channel: string; python: 'N170' | 'N400' | 'P3' | 'MMN'; bins: [number, number]; subjects: number[] }[] = [
  { value: 'n170', label: 'N170', contrast: 'faces − cars', channel: 'PO8', python: 'N170', bins: [1, 2], subjects: [2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40] },
  { value: 'n400', label: 'N400', contrast: 'unrelated − related', channel: 'CPz', python: 'N400', bins: [1, 2], subjects: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39] },
  { value: 'p3', label: 'P3', contrast: 'rare − frequent', channel: 'Pz', python: 'P3', bins: [1, 2], subjects: [1, 2, 3, 4, 5, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34, 36, 37, 38, 39] },
  { value: 'mmn', label: 'MMN', contrast: 'deviants − standards', channel: 'FCz', python: 'MMN', bins: [1, 2], subjects: [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40] },
];

export interface StDiff {
  paradigm: StParadigm;
  /** ERP CORE participant numbers. */
  subjects: number[];
  channels: string[];
  /** Seconds. */
  times: Float64Array;
  /** diff[subject][channel][time], µV. */
  diff: Float64Array[][];
}

const cache = new Map<StParadigm, Promise<StDiff>>();

/** Each participant's difference wave (condition 1 − condition 2 of the demo file). */
export function loadDiff(paradigm: StParadigm): Promise<StDiff> {
  let p = cache.get(paradigm);
  if (!p) {
    p = loadErpcoreAverages(paradigm as ErpcoreParadigm).then((avg) => {
      const channels = avg.meta.channels_mne;
      if (channels.join() !== ERPCORE_ADJ_CHANNELS.join()) throw new Error('ERP CORE channel order differs from the adjacency');
      const diff = avg.data[0].map((subj, s) => subj.map((row, c) => Float64Array.from(row, (v, t) => v - avg.data[1][s][c][t])));
      return { paradigm, subjects: avg.meta.subjects, channels, times: avg.times, diff };
    });
    p.catch(() => cache.delete(paradigm));
    cache.set(paradigm, p);
  }
  return p;
}

export { ERPCORE_NEIGHBORS };

/** Channels from front to back (left to right within a row), for channel × time maps. */
export const DISPLAY_ORDER = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC3', 'FCz', 'FC4', 'C5', 'C3', 'Cz', 'C4', 'C6', 'CPz', 'P7', 'P3', 'Pz', 'P4', 'P8', 'PO7', 'PO3', 'PO4', 'PO8', 'O1', 'Oz', 'O2'];

/**
 * Participants × (time · channel) rows for a time window, every `decim`-th sample, time-major as
 * MNE's participants × times × channels arrays (index t · nChannels + c).
 */
export function chanTimeRows(d: StDiff, tminS: number, tmaxS: number, decim: number): { X: Float64Array[]; times: number[]; idx: number[] } {
  const idx: number[] = [];
  const t0 = d.times.findIndex((t) => t >= tminS - 1e-9);
  for (let i = t0; i < d.times.length && d.times[i] <= tmaxS + 1e-9; i += decim) idx.push(i);
  const nC = d.channels.length;
  const X = d.diff.map((subj) => {
    const r = new Float64Array(idx.length * nC);
    idx.forEach((ti, k) => {
      for (let c = 0; c < nC; c++) r[k * nC + c] = subj[c][ti];
    });
    return r;
  });
  return { X, times: idx.map((i) => d.times[i]), idx };
}

/** The ERP CORE credit used in the demo notes. */
export const ERPCORE_CREDIT = 'Data: ERP CORE by Emily S. Kappenman and Steven J. Luck, CC BY-SA 4.0.';
