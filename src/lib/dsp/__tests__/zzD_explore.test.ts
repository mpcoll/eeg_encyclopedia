import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { makeMinNorm } from '../inverse';
import { decodeLeadfield, decodeMesh, pickMontage, vertexPlace } from '../../data/sourceModel';
import { decodeNoiseCov, grandAverageNoiseCov } from '../../data/erpcoreSource';
import { decodeAverages } from '../../data/erpcore';

const root = resolve(__dirname, '../../../..');
const buf = (n: string) => { const b = readFileSync(resolve(root, 'public/data', n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const js = (n: string) => JSON.parse(readFileSync(resolve(root, 'public/data', n), 'utf8'));
it('explore', () => {
  const mesh = decodeMesh(js('src_mesh.json'), buf('src_mesh.bin'));
  const lf0 = decodeLeadfield(js('src_lf_fixed.json'), buf('src_lf_fixed.bin'));
  const nc = decodeNoiseCov(js('erpcore_n170_noisecov.json'), buf('erpcore_n170_noisecov.bin'));
  const avg = decodeAverages(js('erpcore_n170.json'), new Int16Array(buf('erpcore_n170.bin')));
  const lf = pickMontage(lf0, nc.meta.channels);
  const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/n170_dspm_mne.json'), 'utf8'));
  const nS = avg.meta.subjects.length; const nT = avg.meta.n_times; const p = 28;
  const ga = (ci: number) => Array.from({ length: p }, (_, c) => { const o = new Float64Array(nT); for (let s = 0; s < nS; s++) for (let t = 0; t < nT; t++) o[t] += avg.data[ci][s][c][t] / nS; return o; });
  const F = ga(0), Cr = ga(1);
  const data: Record<string, Float64Array[]> = { faces: F, diff: F.map((r, c) => r.map((v, t) => v - Cr[c][t])) };
  for (const contrast of ['faces', 'diff'] as const) {
    const C = grandAverageNoiseCov(nc, contrast);
    for (const method of ['MNE', 'dSPM', 'sLORETA', 'eLORETA'] as const) {
      const inv = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, C, method);
      fx.times_ms.forEach((tms: number, k: number) => {
        const ti = Math.round((tms / 1000 - avg.meta.tmin) * avg.meta.sfreq);
        const x = data[contrast].map((r) => r[ti]);
        const est = inv.apply(x);
        let j = 0; for (let i = 1; i < est.length; i++) if (Math.abs(est[i]) > Math.abs(est[j])) j = i;
        const ref = fx[`${contrast}_${method}_${k}`];
        const scale = method === 'MNE' || method === 'eLORETA' ? 1e-9 : 1;
        let err = 0; ref.sample.forEach((v: number, q: number) => { err = Math.max(err, Math.abs(est[q * 97] * scale - v)); });
        console.log(contrast, method, tms, 'browser peak', j, vertexPlace(mesh, j), est[j].toFixed(3), '| MNE peak', ref.peak_vertex, vertexPlace(mesh, ref.peak_vertex), (ref.peak_value / scale).toFixed(3), 'rel err', (err / ref.max_abs).toFixed(4));
      });
    }
  }
});
