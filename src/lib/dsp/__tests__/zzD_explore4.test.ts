import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, vertexPlace } from '../../data/sourceModel';
import { presetSources, gainNorms } from '../../../components/demos/source/mnShared';
import { explorerData, explorerOperator, explorerSummary, SIM_AMPLITUDE } from '../../../components/demos/source/mnSim';
import { explorerCode } from '../../../components/demos/source/code/minimumNorm';
const root = resolve(__dirname, '../../../..');
const buf = (n: string) => { const b = readFileSync(resolve(root, 'public/data', n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const js = (n: string) => JSON.parse(readFileSync(resolve(root, 'public/data', n), 'utf8'));
it('explore4', () => {
  const mesh = decodeMesh(js('src_mesh.json'), buf('src_mesh.bin'));
  const lf = pickMontage(decodeLeadfield(js('src_lf_fixed.json'), buf('src_lf_fixed.bin')), '64');
  const pr = presetSources(mesh, lf); const gn = gainNorms(lf);
  for (const [k, v] of Object.entries(pr)) {
    console.log(k, v, vertexPlace(mesh, v), 'gain', gn[v].toFixed(3), 'sulc', mesh.sulc[v].toFixed(1));
    for (const noise of [0, 0.2, 0.6]) for (const method of ['MNE', 'dSPM', 'sLORETA', 'eLORETA'] as const) for (const depth of method === 'MNE' ? [0, 0.8] : [0.8]) {
      const inv = explorerOperator(lf, method, method === 'eLORETA' ? 0 : depth, 3);
      const d = explorerData(lf, v, noise);
      const r = explorerSummary(mesh, inv, d.x, v);
      console.log(`  noise ${noise} ${method} depth ${depth}: peak ${r.peak} ${vertexPlace(mesh, r.peak)} PLE ${r.pleMm.toFixed(1)} SD ${r.sdMm.toFixed(1)} val@src ${r.trueValue.toFixed(3)} peak ${r.peakValue.toFixed(3)} sigRMS ${d.signalRms.toFixed(2)} noiseRMS ${d.noiseRms.toFixed(2)}`);
      if (k === 'sulcal' && (noise === 0 || noise === 0.2) && (method === 'MNE' || method === 'sLORETA'))
        writeFileSync(`/tmp/claude-0/s/893837794733/scratchpad/src/D/snip_${k}_${noise}_${method}_${depth}.py`, explorerCode({ channels: lf.channels, vertex: v, vertexName: vertexPlace(mesh, v), method, depth, snr: 3, noise: noise ? Float64Array.from(d.x, (x, c) => x - lf.G[c * lf.nSrc + v] * SIM_AMPLITUDE) : null, noiseSd: noise }));
    }
  }
});
