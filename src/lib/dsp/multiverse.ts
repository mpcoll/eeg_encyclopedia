/**
 * A multiverse of N170 measurements on the ERP CORE averages (37 participants): every combination
 * of reference, low-pass filter, baseline, electrode, measurement window and measure, scored on a
 * difference wave and tested across participants. Tested against numpy, scipy and MNE
 * (src/lib/dsp/__tests__/multiverse.test.ts, fixture from data/scripts/make_stats_z_fixtures.py).
 */
import { butterSos, iirFilter, type Section } from './filterDesign';
import { pTwoSided } from './stats';

export type MvEffect = 'category' | 'lateral';
export type MvRef = 'average' | 'Cz';
export type MvLowpass = 'none' | '30' | '20';
export type MvBaseline = '200' | '100';
export type MvSite = 'PO8' | 'P8' | 'PO8P8' | 'O2';
export type MvWindow = '110-150' | '120-170' | '100-200' | '140-180';
export type MvMeasure = 'mean' | 'peak' | 'adaptive';

export const MV_CHOICES = {
  ref: ['average', 'Cz'] as MvRef[],
  lowpass: ['none', '30', '20'] as MvLowpass[],
  baseline: ['200', '100'] as MvBaseline[],
  site: ['PO8', 'P8', 'PO8P8', 'O2'] as MvSite[],
  window: ['110-150', '120-170', '100-200', '140-180'] as MvWindow[],
  measure: ['mean', 'peak', 'adaptive'] as MvMeasure[],
};

export type MvChoiceKey = keyof typeof MV_CHOICES;
export const MV_KEYS: MvChoiceKey[] = ['ref', 'lowpass', 'baseline', 'site', 'window', 'measure'];

export const MV_LABELS: { [K in MvChoiceKey]: { title: string; options: Record<string, string> } } = {
  ref: { title: 'Reference', options: { average: 'average', Cz: 'Cz' } },
  lowpass: { title: 'Low-pass', options: { none: 'none', '30': '30 Hz', '20': '20 Hz' } },
  baseline: { title: 'Baseline', options: { '200': '−200–0 ms', '100': '−100–0 ms' } },
  site: { title: 'Electrode', options: { PO8: 'PO8', P8: 'P8', PO8P8: 'PO8+P8', O2: 'O2' } },
  window: { title: 'Window', options: { '110-150': '110–150', '120-170': '120–170', '100-200': '100–200', '140-180': '140–180' } },
  measure: { title: 'Measure', options: { mean: 'mean', peak: 'peak', adaptive: 'adaptive mean' } },
};

/** Right-hemisphere sites and their left homologues (for the lateral contrast). */
const SITE_CHANNELS: Record<MvSite, { right: string[]; left: string[] }> = {
  PO8: { right: ['PO8'], left: ['PO7'] },
  P8: { right: ['P8'], left: ['P7'] },
  PO8P8: { right: ['PO8', 'P8'], left: ['PO7', 'P7'] },
  O2: { right: ['O2'], left: ['O1'] },
};

export interface MvSpec {
  ref: MvRef;
  lowpass: MvLowpass;
  baseline: MvBaseline;
  site: MvSite;
  window: MvWindow;
  measure: MvMeasure;
}

export interface MvResult extends MvSpec {
  /** One score per participant (µV): faces − cars, or right − left for faces. */
  scores: number[];
  mean: number;
  sd: number;
  dz: number;
  t: number;
  p: number;
}

/** The ERP CORE authors' recommended N170 measurement: PO8, faces − cars, mean amplitude 110–150 ms, baseline −200–0, average reference, no low-pass. */
export const AUTHORS_SPEC: MvSpec = { ref: 'average', lowpass: 'none', baseline: '200', site: 'PO8', window: '110-150', measure: 'mean' };

export const specKey = (s: MvSpec) => MV_KEYS.map((k) => s[k]).join('|');

/** Index of the sample nearest to a time in ms. */
function nearest(times: ArrayLike<number>, ms: number): number {
  let best = 0;
  for (let i = 1; i < times.length; i++) if (Math.abs(times[i] * 1000 - ms) < Math.abs(times[best] * 1000 - ms)) best = i;
  return best;
}

/** Number of samples on each side of the peak averaged by the adaptive mean (±11.7 ms at 256 Hz). */
export const ADAPTIVE_HALF = 3;

/** Score a difference wave in a window (window edges: nearest samples, inclusive, as ERPLAB does). */
export function measureWave(x: ArrayLike<number>, times: ArrayLike<number>, win: [number, number], measure: MvMeasure): number {
  const i0 = nearest(times, win[0]);
  const i1 = nearest(times, win[1]);
  if (measure === 'mean') {
    let s = 0;
    for (let i = i0; i <= i1; i++) s += x[i];
    return s / (i1 - i0 + 1);
  }
  let ip = i0;
  for (let i = i0 + 1; i <= i1; i++) if (x[i] < x[ip]) ip = i; // the N170 is negative
  if (measure === 'peak') return x[ip];
  let s = 0;
  for (let i = ip - ADAPTIVE_HALF; i <= ip + ADAPTIVE_HALF; i++) s += x[i];
  return s / (2 * ADAPTIVE_HALF + 1);
}

export const windowMs = (w: MvWindow) => w.split('-').map(Number) as [number, number];

/** 4th-order Butterworth low-pass, applied forward and backward (MNE method='iir', phase='zero'). */
export function lowpassSos(cutoff: number, sfreq: number): Section[] {
  return butterSos(4, cutoff / (sfreq / 2), 'lowpass');
}

export interface MvInput {
  times: Float64Array;
  sfreq: number;
  channels: string[];
  /** data[condition][subject][channel], condition 0 = faces, 1 = cars. */
  data: Float64Array[][][];
}

/** Difference waves for every reference × low-pass × baseline × site combination. */
export function differenceWaves(input: MvInput, effect: MvEffect, subjects: number[]): Map<string, Float64Array[]> {
  const { times, sfreq, channels, data } = input;
  const ch = (name: string) => {
    const i = channels.indexOf(name);
    if (i < 0) throw new Error(`channel ${name} not in data`);
    return i;
  };
  const sos = { '30': lowpassSos(30, sfreq), '20': lowpassSos(20, sfreq) };
  const out = new Map<string, Float64Array[]>();
  const avg = (cond: number, s: number, names: string[], ref: MvRef) => {
    const n = times.length;
    const y = new Float64Array(n);
    const cz = data[cond][s][ch('Cz')];
    for (const name of names) {
      const x = data[cond][s][ch(name)];
      for (let i = 0; i < n; i++) y[i] += (x[i] - (ref === 'Cz' ? cz[i] : 0)) / names.length;
    }
    return y;
  };
  for (const ref of MV_CHOICES.ref)
    for (const site of MV_CHOICES.site) {
      const raw = subjects.map((s) => {
        const sc = SITE_CHANNELS[site];
        const a = avg(0, s, sc.right, ref);
        const b = effect === 'category' ? avg(1, s, sc.right, ref) : avg(0, s, sc.left, ref);
        return a.map((v, i) => v - b[i]);
      });
      for (const lp of MV_CHOICES.lowpass) {
        const filtered = lp === 'none' ? raw : raw.map((x) => iirFilter(sos[lp], x, 'zero'));
        for (const bl of MV_CHOICES.baseline) {
          const i0 = nearest(times, -Number(bl));
          const i1 = nearest(times, 0);
          const waves = filtered.map((x) => {
            let m = 0;
            for (let i = i0; i <= i1; i++) m += x[i];
            m /= i1 - i0 + 1;
            return x.map((v) => v - m);
          });
          out.set([ref, lp, bl, site].join('|'), waves);
        }
      }
    }
  return out;
}

/** Every specification: score each participant, then a one-sample t-test of the scores against 0 and d_z. */
export function runMultiverse(input: MvInput, effect: MvEffect, subjects: number[]): MvResult[] {
  const waves = differenceWaves(input, effect, subjects);
  const res: MvResult[] = [];
  for (const ref of MV_CHOICES.ref)
    for (const lowpass of MV_CHOICES.lowpass)
      for (const baseline of MV_CHOICES.baseline)
        for (const site of MV_CHOICES.site) {
          const w = waves.get([ref, lowpass, baseline, site].join('|'))!;
          for (const window of MV_CHOICES.window)
            for (const measure of MV_CHOICES.measure) {
              const scores = w.map((x) => measureWave(x, input.times, windowMs(window), measure));
              const n = scores.length;
              const m = scores.reduce((a, b) => a + b, 0) / n;
              const s = Math.sqrt(scores.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1));
              const t = m / (s / Math.sqrt(n));
              res.push({ ref, lowpass, baseline, site, window, measure, scores, mean: m, sd: s, dz: m / s, t, p: pTwoSided(t, n - 1) });
            }
        }
  return res;
}
