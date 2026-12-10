import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage } from '../../data/sourceModel';
import { sweep, SWEEP_METHODS } from '../../../components/demos/source/mnSim';
import { sweepCode } from '../../../components/demos/source/code/minimumNorm';
const root = resolve(__dirname, '../../../..');
const buf = (n: string) => { const b = readFileSync(resolve(root, 'public/data', n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const js = (n: string) => JSON.parse(readFileSync(resolve(root, 'public/data', n), 'utf8'));
it('explore5', () => {
  const mesh = decodeMesh(js('src_mesh.json'), buf('src_mesh.bin'));
  const lf0 = decodeLeadfield(js('src_lf_fixed.json'), buf('src_lf_fixed.bin'));
  for (const mont of ['64', 'erpcore', '19'] as const) {
    const lf = pickMontage(lf0, mont);
    for (const m of SWEEP_METHODS) {
      const r = sweep(mesh, lf, m);
      console.log(mont, m, 'medPLE', r.medianPle.toFixed(1), 'zero', (100 * r.zeroFraction).toFixed(1), 'weak', r.plWeak.toFixed(1), 'strong', r.plStrong.toFixed(1), 'medSD', r.medianSd.toFixed(1));
      if (mont === '64' && (m === 'MNE' || m === 'dSPM')) writeFileSync(`/tmp/claude-0/s/893837794733/scratchpad/src/D/sweep_${mont}_${m}.py`, sweepCode({ channels: lf.channels, method: m }));
    }
  }
});
