/**
 * Checks for the source/minimum-norm and source/noise-covariance demos: the browser's N170 eLORETA
 * against MNE-Python 1.13 (fixture from data/scripts/make_minimum_norm_data.py), the explorer numbers
 * quoted on the page (verified against MNE with the page's code panel), the zero localization error of
 * sLORETA, and the scaling of dSPM with the noise covariance.
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage } from '../../data/sourceModel';
import { decodeNoiseCov } from '../../data/erpcoreSource';
import { decodeAverages } from '../../data/erpcore';
import { makeMinNorm } from '../inverse';
import { presetSources, absArgmax } from '../../../components/demos/source/mnShared';
import { explorerData, explorerOperator, explorerSummary, sweep } from '../../../components/demos/source/mnSim';
import { column, grandAverageData, n170Operator, sampleAt } from '../../../components/demos/source/mnReal';
import { meanOver, whitenedGfp } from '../../../components/demos/source/ncSim';
import { naveCov } from '../../../components/demos/source/NCNave';

const root = resolve(__dirname, '../../../..');
const buf = (n: string) => { const b = readFileSync(resolve(root, 'public/data', n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const js = (n: string) => JSON.parse(readFileSync(resolve(root, 'public/data', n), 'utf8'));
const mesh = decodeMesh(js('src_mesh.json'), buf('src_mesh.bin'));
const lfAll = decodeLeadfield(js('src_lf_fixed.json'), buf('src_lf_fixed.bin'));

describe('minimum-norm explorer', () => {
  const lf = pickMontage(lfAll, '64');
  const v = presetSources(mesh, lf).sulcal;
  it('sulcal source, MNE with depth 0.8, no noise (MNE-Python: vertex 1444, 24.6 mm, 39.9 mm)', () => {
    const s = explorerSummary(mesh, explorerOperator(lf, 'MNE', 0.8, 3), explorerData(lf, v, 0).x, v);
    expect(v).toBe(1820);
    expect(s.peak).toBe(1444);
    expect(s.pleMm).toBeCloseTo(24.6, 1);
    expect(s.sdMm).toBeCloseTo(39.9, 1);
  });
  it('sLORETA and eLORETA put the peak on the source', () => {
    for (const m of ['sLORETA', 'eLORETA'] as const) {
      const s = explorerSummary(mesh, explorerOperator(lf, m, 0.8, 3), explorerData(lf, v, 0).x, v);
      expect(s.pleMm).toBe(0);
    }
  });
  it('sLORETA has zero localization error for every ico-3 source', () => {
    expect(sweep(mesh, lf, 'sLORETA').zeroFraction).toBe(1);
  }, 60000);
});

describe('N170 grand average', () => {
  const nc = decodeNoiseCov(js('erpcore_n170_noisecov.json'), buf('erpcore_n170_noisecov.bin'));
  const avg = decodeAverages(js('erpcore_n170.json'), new Int16Array(buf('erpcore_n170.bin')));
  const lf = pickMontage(lfAll, nc.meta.channels);
  const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/n170_dspm_mne.json'), 'utf8'));

  it('eLORETA matches MNE-Python', () => {
    for (const c of ['faces', 'diff'] as const) {
      const inv = n170Operator(lf, nc, c, 'eLORETA');
      const data = grandAverageData(avg, c);
      fx.times_ms.forEach((ms: number, k: number) => {
        const est = inv.apply(column(data, sampleAt(avg, ms)));
        const ref = fx[`${c}_eLORETA_${k}`];
        let err = 0;
        ref.sample.forEach((r: number, q: number) => { err = Math.max(err, Math.abs(est[q * 97] * 1e-9 - r)); });
        expect(err / ref.max_abs).toBeLessThan(5e-3);
        expect(absArgmax(est)).toBe(ref.peak_vertex);
      });
    }
  });

  it('dSPM values scale as 1/√k with the covariance, and the whitened baseline is about 1', () => {
    const data = grandAverageData(avg, 'diff');
    const t = sampleAt(avg, 129);
    const g = { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc };
    const ok = makeMinNorm(g, naveCov(nc, 'diff', 'correct'), 'dSPM').apply(column(data, t));
    const big = makeMinNorm(g, naveCov(nc, 'diff', 'S'), 'dSPM').apply(column(data, t));
    const S = nc.meta.subjects.length;
    expect(absArgmax(ok)).toBe(absArgmax(big));
    expect(big[absArgmax(ok)] / ok[absArgmax(ok)]).toBeCloseTo(1 / Math.sqrt(S), 6);
    expect(ok[absArgmax(ok)]).toBeCloseTo(-32.18, 1);
    const gfp = whitenedGfp(naveCov(nc, 'diff', 'correct'), data);
    expect(meanOver(gfp, 0, sampleAt(avg, 0))).toBeCloseTo(0.97, 1);
  });
});
