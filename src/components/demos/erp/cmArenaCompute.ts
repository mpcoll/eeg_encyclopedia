/**
 * The computation of CMArena (300 simulated averages per measure and 400 per point of the bias
 * curves: seconds on a phone), kept apart from the component so that it can run in a Web Worker
 * (cmArena.worker.ts).
 */
import { gaussian, rng } from '../../../lib/dsp/random';
import { CMP_TIMES, expectedAverage, simulateAverage, type CmpSimParams } from './cmpSim';
import { MEASURES, finite, mean, sd, type MeasureId } from './cmpMeasures';

export const NS = [5, 10, 20, 40, 80, 160];
export const R = 300;
export const R_CURVE = 400;
export const CMP_WINDOWS = {
  narrow: { t0: 0.35, t1: 0.45, label: '350–450 ms' },
  std: { t0: 0.3, t1: 0.6, label: '300–600 ms' },
  wide: { t0: 0.2, t1: 0.8, label: '200–800 ms' },
} as const;
export type CmpWinKey = keyof typeof CMP_WINDOWS;
export const AMP: MeasureId[] = ['peak', 'mean', 'area', 'adaptive'];
export const LAT: MeasureId[] = ['peakLat', 'fpl', 'fal', 'centroid'];

export interface Row {
  id: MeasureId;
  nf: number;
  bias: number;
  sd: number;
  sens: number;
  undefinedPct: number;
}

/** Noise-free score, and its change for a 1 µV larger (amplitude) or 1 ms later (latency) component. */
function noiseFree(id: MeasureId, p: CmpSimParams, w: { t0: number; t1: number }) {
  const m = MEASURES[id];
  const nf = m.f(expectedAverage(p), CMP_TIMES, w);
  // amplitude: +1 µV; latency: +20 ms = 5 samples (a 1 ms shift is below the 4 ms sample spacing of the peak), per ms
  const moved = m.kind === 'amplitude' ? expectedAverage({ ...p, amp: p.amp + 1 }) : expectedAverage(p, 0.02);
  return { nf, sens: (m.f(moved, CMP_TIMES, w) - nf) / (m.kind === 'amplitude' ? 1 : 20) };
}

/** Everything the arena shows for the given simulation, measurement window and seed. */
export function cmArenaRun(p: CmpSimParams, wk: CmpWinKey, s: number) {
  const w = CMP_WINDOWS[wk];
  const randn = gaussian(rng(1000 * s + 17));
  const ids = [...AMP, ...LAT];
  const vals: Record<string, number[]> = Object.fromEntries(ids.map((id) => [id, []]));
  const examples: Float64Array[] = [];
  for (let r = 0; r < R; r++) {
    const y = simulateAverage(p, randn);
    if (r < 3) examples.push(y);
    for (const id of ids) vals[id].push(MEASURES[id].f(y, CMP_TIMES, w));
  }
  const rows: Row[] = ids.map((id) => {
    const { nf, sens } = noiseFree(id, p, w);
    const v = finite(vals[id]);
    return { id, nf, bias: mean(v) - nf, sd: sd(v), sens, undefinedPct: (100 * (R - v.length)) / R };
  });
  // Bias of the amplitude measures against the number of trials, in µV of the true P3
  const curves = AMP.map((id) => ({ id, ys: [] as number[] }));
  for (const n of NS) {
    const q = { ...p, nTrials: n };
    const ref = AMP.map((id) => noiseFree(id, q, w));
    // the same random numbers for every N, so that the curves are smooth in N
    const rn = gaussian(rng(1000 * s + 31));
    const v: number[][] = AMP.map(() => []);
    for (let r = 0; r < R_CURVE; r++) {
      const y = simulateAverage(q, rn);
      AMP.forEach((id, j) => v[j].push(MEASURES[id].f(y, CMP_TIMES, w)));
    }
    AMP.forEach((_, j) => curves[j].ys.push((mean(finite(v[j])) - ref[j].nf) / ref[j].sens));
  }
  return { rows, examples, expected: expectedAverage(p), w, curves };
}

export type CmArenaResult = ReturnType<typeof cmArenaRun>;
