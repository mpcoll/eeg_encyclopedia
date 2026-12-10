/**
 * Baseline choice on the ERP CORE participant averages (preprocessing/epoching-baseline):
 * the two waves compared at the authors' channel (or contralateral and ipsilateral waves for the
 * N2pc and LRP), re-baselined with any interval, and the group statistics of the difference.
 */
import { contraIpsi, meanInWindow, type ErpcoreAverages, type ErpcoreParadigm } from '../../../lib/data/erpcore';
import { pTwoSided } from '../../../lib/dsp/stats';

export const EB_LATERAL: Partial<Record<ErpcoreParadigm, string>> = { n2pc: 'PO7', lrp: 'C3' };

/** The two waves of one participant, before any re-baselining: [A, B] (or [contra, ipsi]). */
export function pairWaves(avg: ErpcoreAverages, p: ErpcoreParadigm, s: number): [Float64Array, Float64Array] {
  const left = EB_LATERAL[p];
  if (left) {
    const { contra, ipsi } = contraIpsi(avg, s, left);
    return [contra, ipsi];
  }
  const c = avg.meta.channels.indexOf(avg.meta.measurement.channel);
  return [Float64Array.from(avg.data[0][s][c]), Float64Array.from(avg.data[1][s][c])];
}

export function groupT(x: number[]) {
  const n = x.length;
  const mean = x.reduce((a, v) => a + v, 0) / n;
  const sd = Math.sqrt(x.reduce((a, v) => a + (v - mean) ** 2, 0) / (n - 1));
  const t = (mean / sd) * Math.sqrt(n);
  return { mean, sd, t, p: pTwoSided(t, n - 1), dz: mean / sd, n };
}

export interface BaselineResult {
  /** Grand averages of the two waves after re-baselining. */
  ga: [Float64Array, Float64Array];
  /** Difference (A - B) in the baseline interval before correction, per participant. */
  baseDiff: ReturnType<typeof groupT>;
  /** Difference in the measurement window after correction. */
  effect: ReturnType<typeof groupT>;
}

export function baselineOnReal(avg: ErpcoreAverages, p: ErpcoreParadigm, base: [number, number] | null): BaselineResult {
  const nS = avg.meta.subjects.length;
  const n = avg.meta.n_times;
  const win = avg.meta.measurement.window_ms;
  const ga: [Float64Array, Float64Array] = [new Float64Array(n), new Float64Array(n)];
  const bd: number[] = [];
  const ef: number[] = [];
  for (let s = 0; s < nS; s++) {
    const [a, b] = pairWaves(avg, p, s);
    const ba = base ? meanInWindow(a, avg.times, base) : 0;
    const bb = base ? meanInWindow(b, avg.times, base) : 0;
    for (let i = 0; i < n; i++) {
      ga[0][i] += (a[i] - ba) / nS;
      ga[1][i] += (b[i] - bb) / nS;
    }
    bd.push(ba - bb);
    ef.push(meanInWindow(a, avg.times, win) - ba - (meanInWindow(b, avg.times, win) - bb));
  }
  return { ga, baseDiff: groupT(bd), effect: groupT(ef) };
}
