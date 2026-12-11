import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import ref from './fixtures/microstates_pycrostates.json';
import {
  backfit,
  findPeaks,
  gfp,
  gfpPeaks,
  goodMask,
  mapCorrelations,
  modKMeans,
  modKMeansRun,
  segmentationParams,
  transitionMatrix,
} from '../microstates';

// The demo recording exactly as the browser decodes it.
const meta = JSON.parse(readFileSync('public/data/ms_eegbci.json', 'utf8'));
const buf = readFileSync('public/data/ms_eegbci.bin');
const i16 = new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2);
const nCh: number = meta.channels.length;
const nT: number = meta.n_times;
function recording(cond: string): Float64Array[] {
  const ci = meta.conditions.indexOf(cond);
  return Array.from({ length: nCh }, (_, c) => {
    const s = meta.scale_uv[cond][c];
    return Float64Array.from(i16.subarray((ci * nCh + c) * nT, (ci * nCh + c + 1) * nT), (v) => v * s);
  });
}

describe.each(ref.cases)('microstates vs pycrostates ($cond)', (cs) => {
  const data = recording(cs.cond);
  const mask = goodMask(nT, meta.bad_intervals[cs.cond]);
  const pk = gfpPeaks(data, mask, 2);

  it('GFP and GFP peaks match scipy.signal.find_peaks', () => {
    const good = data.map((ch) => ch.filter((_, t) => mask[t] === 1));
    const g = gfp(good);
    g.forEach((v, i) => expect(v).toBeCloseTo(cs.gfp_good[i], 9));
    expect(pk.idx).toEqual(cs.peaks);
  });

  it.each(cs.runs)('modified k-means from fixed starts, k=$k', (run) => {
    const r = modKMeansRun(pk.X, nCh, run.init, 300, 1e-6);
    expect(r.converged).toBe(run.converged);
    expect(r.gev).toBeCloseTo(run.gev, 10);
    run.maps.flat().forEach((v: number, j: number) => expect(r.maps[j]).toBeCloseTo(v, 8));
  });

  it('browser initialisations reach the same solution as pycrostates n_init=100', () => {
    const r = modKMeans(pk.X, nCh, 4, { nInit: 20, seed: 42 });
    expect(Math.abs(r.gev - cs.full.gev)).toBeLessThan(0.002);
    const C = mapCorrelations(Float64Array.from(cs.full.maps.flat()), r.maps, nCh);
    for (const row of C) expect(Math.max(...row.map(Math.abs))).toBeGreaterThan(0.99);
  });

  it('back-fitting with smoothing, edge rejection and parameters', () => {
    const maps = Float64Array.from(cs.runs[1].maps.flat());
    const lab0 = backfit(data, maps, { factor: 0, rejectEdges: false, mask });
    expect(Array.from(lab0)).toEqual(cs.labels_nosmooth);
    const lab = backfit(data, maps, { factor: 10, halfWindow: 5, rejectEdges: true, mask });
    expect(Array.from(lab)).toEqual(cs.labels);
    const p = segmentationParams(lab, data, maps, meta.sfreq);
    p.forEach((q, s) => {
      const e = (cs.params as Record<string, Record<string, number>>)[String(s)];
      expect(q.meandurs).toBeCloseTo(e.meandurs, 10);
      expect(q.occurrences).toBeCloseTo(e.occurrences, 10);
      expect(q.timecov).toBeCloseTo(e.timecov, 10);
      expect(q.meanCorr).toBeCloseTo(e.mean_corr, 8);
      expect(q.gev).toBeCloseTo(e.gev, 8);
    });
    const T = transitionMatrix(lab, 4);
    T.flat().forEach((v, j) => expect(v).toBeCloseTo(cs.transitions.flat()[j], 12));
  });
});

describe('findPeaks edge cases (scipy semantics)', () => {
  it('plateaus give their middle sample and distance keeps the higher peak', () => {
    expect(findPeaks([0, 1, 1, 1, 0, 2, 0], 1)).toEqual([2, 5]);
    expect(findPeaks([0, 3, 0, 2, 0, 1, 0], 3)).toEqual([1, 5]);
    expect(findPeaks([0, 1, 0, 3, 0], 3)).toEqual([3]);
  });
});
