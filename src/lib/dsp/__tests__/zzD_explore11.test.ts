import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, vertexPlace } from '../../data/sourceModel';
import { decodeNoiseCov } from '../../data/erpcoreSource';
import { decodeAverages } from '../../data/erpcore';
import { grandAverageData, n170Operator, sampleAt, column, topRegions, maxOverTime } from '../../../components/demos/source/mnReal';
import { absArgmax } from '../../../components/demos/source/mnShared';
const root = resolve(__dirname, '../../../..');
const buf = (n: string) => { const b = readFileSync(resolve(root, 'public/data', n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const js = (n: string) => JSON.parse(readFileSync(resolve(root, 'public/data', n), 'utf8'));
it('explore11', () => {
  const mesh = decodeMesh(js('src_mesh.json'), buf('src_mesh.bin'));
  const nc = decodeNoiseCov(js('erpcore_n170_noisecov.json'), buf('erpcore_n170_noisecov.bin'));
  const avg = decodeAverages(js('erpcore_n170.json'), new Int16Array(buf('erpcore_n170.bin')));
  const lf = pickMontage(decodeLeadfield(js('src_lf_fixed.json'), buf('src_lf_fixed.bin')), nc.meta.channels);
  for (const c of ['diff', 'faces'] as const) {
    const data = grandAverageData(avg, c);
    for (const m of ['MNE', 'dSPM', 'sLORETA', 'eLORETA'] as const) {
      const inv = n170Operator(lf, nc, c, m);
      for (const ms of [129, 168]) {
        const t = sampleAt(avg, ms); const est = inv.apply(column(data, t)); const p = absArgmax(est);
        console.log('N', c, m, ms, (avg.meta.tmin * 1000 + t * 1000 / avg.meta.sfreq).toFixed(1), p, vertexPlace(mesh, p), est[p].toPrecision(3), JSON.stringify(topRegions(mesh, est)), 'max0-400', maxOverTime(inv, data, avg, 0, 400).toPrecision(3));
      }
    }
  }
});
