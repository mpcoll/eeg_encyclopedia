import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, vertexPlace } from '../../data/sourceModel';
import { presetSources } from '../../../components/demos/source/mnShared';
import { explorerData, explorerOperator, explorerSummary } from '../../../components/demos/source/mnSim';
const root = resolve(__dirname, '../../../..');
const buf = (n: string) => { const b = readFileSync(resolve(root, 'public/data', n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const js = (n: string) => JSON.parse(readFileSync(resolve(root, 'public/data', n), 'utf8'));
it('explore10', () => {
  const mesh = decodeMesh(js('src_mesh.json'), buf('src_mesh.bin'));
  const lf = pickMontage(decodeLeadfield(js('src_lf_fixed.json'), buf('src_lf_fixed.bin')), '64');
  const P = presetSources(mesh, lf);
  for (const [k, v] of Object.entries(P)) {
    console.log('PRESET', k, v, vertexPlace(mesh, v));
    for (const noise of [0, 0.2, 0.6]) for (const [m, d] of [['MNE', 0], ['MNE', 0.8], ['dSPM', 0.8], ['sLORETA', 0.8], ['eLORETA', 0.8]] as const) {
      const { x } = explorerData(lf, v, noise); const inv = explorerOperator(lf, m, d, 3);
      const s = explorerSummary(mesh, inv, x, v);
      console.log('R', k, noise, m, d, s.peak, vertexPlace(mesh, s.peak), 'ple', s.pleMm.toFixed(1), 'sd', s.sdMm.toFixed(1), 'peakV', s.peakValue.toPrecision(3), 'true', s.trueValue.toPrecision(3));
    }
  }
});
