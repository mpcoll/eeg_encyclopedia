import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { makeMinNorm } from '../inverse';
import { decodeLeadfield, decodeMesh, pickMontage, prettyLabel } from '../../data/sourceModel';
import { decodeNoiseCov, grandAverageNoiseCov } from '../../data/erpcoreSource';
import { decodeAverages } from '../../data/erpcore';
const root = resolve(__dirname, '../../../..');
const buf = (n: string) => { const b = readFileSync(resolve(root, 'public/data', n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const js = (n: string) => JSON.parse(readFileSync(resolve(root, 'public/data', n), 'utf8'));
it('explore2', () => {
  const mesh = decodeMesh(js('src_mesh.json'), buf('src_mesh.bin'));
  const lf0 = decodeLeadfield(js('src_lf_fixed.json'), buf('src_lf_fixed.bin'));
  const nc = decodeNoiseCov(js('erpcore_n170_noisecov.json'), buf('erpcore_n170_noisecov.bin'));
  const avg = decodeAverages(js('erpcore_n170.json'), new Int16Array(buf('erpcore_n170.bin')));
  const lf = pickMontage(lf0, nc.meta.channels);
  const nS = avg.meta.subjects.length; const nT = avg.meta.n_times; const p = 28;
  const ga = (ci: number) => Array.from({ length: p }, (_, c) => { const o = new Float64Array(nT); for (let s = 0; s < nS; s++) for (let t = 0; t < nT; t++) o[t] += avg.data[ci][s][c][t] / nS; return o; });
  const F = ga(0), Cr = ga(1);
  const data: Record<string, Float64Array[]> = { faces: F, cars: Cr, diff: F.map((r, c) => r.map((v, t) => v - Cr[c][t])) };
  // GFP peak times
  for (const k of ['faces', 'diff'] as const) {
    let best = 0, bt = 0;
    for (let t = 0; t < nT; t++) { const tm = avg.meta.tmin + t / 256; if (tm < 0.05 || tm > 0.25) continue; let m = 0; for (let c = 0; c < p; c++) m += data[k][c][t] / p; let g = 0; for (let c = 0; c < p; c++) g += (data[k][c][t] - m) ** 2; if (g > best) { best = g; bt = tm; } }
    const po8 = nc.meta.channels.indexOf('PO8');
    let mn = 0, mt = 0; for (let t = 0; t < nT; t++) { const tm = avg.meta.tmin + t / 256; if (tm < 0.05 || tm > 0.25) continue; if (data[k][po8][t] < mn) { mn = data[k][po8][t]; mt = tm; } }
    console.log(k, 'GFP peak', (bt * 1000).toFixed(1), 'ms; PO8 min', mn.toFixed(2), 'at', (mt * 1000).toFixed(1));
  }
  for (const contrast of ['faces', 'diff'] as const) {
    const C = grandAverageNoiseCov(nc, contrast);
    for (const method of ['MNE', 'dSPM', 'sLORETA', 'eLORETA'] as const) {
      const inv = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, C, method);
      for (const tms of [129, 145, 168]) {
        const ti = Math.round((tms / 1000 - avg.meta.tmin) * 256);
        const est = inv.apply(data[contrast].map((r) => r[ti]));
        const a = Array.from(est, Math.abs); const sorted = [...a].sort((x, y) => y - x); const thr = sorted[Math.floor(a.length * 0.03)];
        const cnt: Record<string, number> = {};
        a.forEach((v, j) => { if (v >= thr) { const l = mesh.label[j]; const key = (mesh.hemi[j] ? 'R ' : 'L ') + (l >= 0 ? prettyLabel(mesh.labelNames[l]) : 'medial wall'); cnt[key] = (cnt[key] ?? 0) + 1; } });
        const top = Object.entries(cnt).sort((x, y) => y[1] - x[1]).slice(0, 6).map(([k, v]) => `${k}:${v}`).join(', ');
        console.log(contrast, method, tms, 'max', sorted[0].toFixed(2), 'top3%:', top);
      }
    }
  }
});
