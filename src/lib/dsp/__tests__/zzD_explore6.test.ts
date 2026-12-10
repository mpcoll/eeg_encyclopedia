import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, vertexPlace } from '../../data/sourceModel';
import { decodeNoiseCov } from '../../data/erpcoreSource';
import { decodeAverages } from '../../data/erpcore';
import { column, grandAverageData, n170Operator, sampleAt, topRegions, maxOverTime } from '../../../components/demos/source/mnReal';
import { absArgmax } from '../../../components/demos/source/mnShared';
import { n170Code } from '../../../components/demos/source/code/minimumNorm';
import { erpcoreLoader } from '../../../components/demos/erp/code/erpcore';
const root = resolve(__dirname, '../../../..');
const buf = (n: string) => { const b = readFileSync(resolve(root, 'public/data', n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const js = (n: string) => JSON.parse(readFileSync(resolve(root, 'public/data', n), 'utf8'));
it('explore6', () => {
  const mesh = decodeMesh(js('src_mesh.json'), buf('src_mesh.bin'));
  const nc = decodeNoiseCov(js('erpcore_n170_noisecov.json'), buf('erpcore_n170_noisecov.bin'));
  const lf = pickMontage(decodeLeadfield(js('src_lf_fixed.json'), buf('src_lf_fixed.bin')), nc.meta.channels);
  const avg = decodeAverages(js('erpcore_n170.json'), new Int16Array(buf('erpcore_n170.bin')));
  for (const contrast of ['diff', 'faces'] as const) for (const method of ['MNE', 'dSPM', 'sLORETA', 'eLORETA'] as const) {
    const data = grandAverageData(avg, contrast); const inv = n170Operator(lf, nc, contrast, method);
    const lim = maxOverTime(inv, data, avg, 0, 400);
    for (const ms of [129, 168]) {
      const t = sampleAt(avg, ms); const est = inv.apply(column(data, t)); const p = absArgmax(est);
      console.log(contrast, method, ((avg.meta.tmin + t / 256) * 1000).toFixed(1), 'peak', p, vertexPlace(mesh, p), est[p].toPrecision(3), 'lim', lim.toPrecision(3), topRegions(mesh, est).map((r) => r.name + ':' + r.n).join(', '));
    }
    if (contrast === 'diff' && method === 'dSPM') writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/src/D/n170_diff_dSPM.py', n170Code({ subjects: avg.meta.subjects, loader: erpcoreLoader('N170', avg.meta.subjects), channels: lf.channels, contrast, method, tMs: (avg.meta.tmin + sampleAt(avg, 129) / 256) * 1000 }));
  }
});
