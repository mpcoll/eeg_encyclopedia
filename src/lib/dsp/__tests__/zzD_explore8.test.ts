import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, vertexPlace } from '../../data/sourceModel';
import { decodeNoiseCov, decodeBaseline } from '../../data/erpcoreSource';
import { decodeAverages } from '../../data/erpcore';
import { makeMinNorm } from '../inverse';
import { column, grandAverageData, sampleAt } from '../../../components/demos/source/mnReal';
import { absArgmax } from '../../../components/demos/source/mnShared';
import { whitenedGfp, meanOver, samplesResult } from '../../../components/demos/source/ncSim';
import { naveCov } from '../../../components/demos/source/NCNave';
import { naveCode, samplesCode } from '../../../components/demos/source/code/minimumNorm';
import { erpcoreLoader } from '../../../components/demos/erp/code/erpcore';
const root = resolve(__dirname, '../../../..');
const buf = (n: string) => { const b = readFileSync(resolve(root, 'public/data', n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const js = (n: string) => JSON.parse(readFileSync(resolve(root, 'public/data', n), 'utf8'));
it('explore8', () => {
  const mesh = decodeMesh(js('src_mesh.json'), buf('src_mesh.bin'));
  const nc = decodeNoiseCov(js('erpcore_n170_noisecov.json'), buf('erpcore_n170_noisecov.bin'));
  const lf = pickMontage(decodeLeadfield(js('src_lf_fixed.json'), buf('src_lf_fixed.bin')), nc.meta.channels);
  const avg = decodeAverages(js('erpcore_n170.json'), new Int16Array(buf('erpcore_n170.bin')));
  for (const contrast of ['diff', 'faces'] as const) for (const scale of ['correct', 'S', 'single', 'tenth'] as const) {
    const data = grandAverageData(avg, contrast); const C = naveCov(nc, contrast, scale);
    const g = whitenedGfp(C, data); const t = sampleAt(avg, 129);
    const est = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, C, 'dSPM', { lambda2: 1 / 9, depth: 0.8 }).apply(column(data, t));
    const p = absArgmax(est);
    console.log(contrast, scale, 'base', meanOver(g, 0, sampleAt(avg, 0)).toFixed(3), 'at129', g[t].toFixed(2), 'peak', est[p].toFixed(2), vertexPlace(mesh, p), 'above10', est.filter((v) => Math.abs(v) >= 10).length);
    if (scale === 'S' && contrast === 'diff') writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/src/D/nave_diff_S.py', naveCode({ subjects: avg.meta.subjects, loader: erpcoreLoader('N170', avg.meta.subjects), channels: lf.channels, contrast, scale }));
    if (scale === 'single' && contrast === 'faces') writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/src/D/nave_faces_single.py', naveCode({ subjects: avg.meta.subjects, loader: erpcoreLoader('N170', avg.meta.subjects), channels: lf.channels, contrast, scale }));
  }
  const b = decodeBaseline(js('erpcore_n170_baseline.json'), buf('erpcore_n170_baseline.bin'));
  for (const [k, m] of [[2, 'empirical'], [72, 'empirical'], [2, 'shrunk'], [2, 'ledoit_wolf']] as const) {
    const r = samplesResult(b, k, m); const v = Array.from(r.variance);
    console.log('samples', k, m, 'mean', (v.reduce((a, c) => a + c, 0) / v.length).toFixed(2), 'max', Math.max(...v).toFixed(1), 'min', Math.min(...v).toFixed(2), 'loglik', r.loglik.toFixed(2), 'alpha', r.est.shrinkage);
    writeFileSync(`/tmp/claude-0/s/893837794733/scratchpad/src/D/samples_${k}_${m}.py`, samplesCode({ loader: erpcoreLoader('N170', [b.meta.subject]), subject: b.meta.subject, k, method: m }));
  }
});
