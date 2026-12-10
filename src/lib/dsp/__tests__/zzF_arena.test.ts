import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, vertexNeighbors } from '../../data/sourceModel';
import { makeLcmv, makeMinNorm } from '../inverse';
import { mxne } from '../sparse';
import * as IC from '../inverseCompare';
const root = resolve(__dirname, '../../../..');
function pair(name: string) {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const b = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}
it('arena recording', () => {
  const mesh = decodeMesh(...pair('src_mesh'));
  const lf0 = decodeLeadfield(...pair('src_lf_fixed'));
  const all = pickMontage(lf0, 'all');
  const lf = pickMontage(lf0, '64'); const gain = { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }; const Cn = IC.brainNoiseCov(lf);
  const mn = Object.fromEntries((['MNE', 'dSPM', 'sLORETA', 'eLORETA'] as const).map((m) => [m, makeMinNorm(gain, Cn, m, m === 'eLORETA' ? { depth: null } : {})])) as any;
  const scs = IC.makeScenarios(mesh, all); scs.correlated.rho = 0.98;
  const areas = IC.vertexAreas(mesh); const nb = vertexNeighbors(mesh);
  for (const [sid, snr] of [['two', 3], ['extended', 3], ['deep', 3], ['focal', 3], ['close', 3], ['close', 1], ['deep', 10]] as const) {
    const res = IC.runArena(lf, Cn, mn, scs[sid], snr, 'recording', 1, mesh, areas, nb, (g, Cd, C) => makeLcmv(g, Cd, C), (g, C, d) => mxne(g, C, d, { alpha: 50 }));
    console.log('ARENA', sid, snr, res.map((r) => `${r.method} ${(1000*r.score.peakError).toFixed(0)} ${r.score.found.filter(Boolean).length} ${(1e4*r.score.areaHalfMax).toFixed(1)} ${(100*r.score.areaNearTruth).toFixed(0)}`).join(' | '));
  }
}, 900000);
