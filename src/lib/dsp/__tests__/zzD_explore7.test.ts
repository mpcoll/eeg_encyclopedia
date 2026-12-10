import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, vertexPlace } from '../../data/sourceModel';
import { decodeNoiseCov, decodeBaseline, grandAverageNoiseCov, meanSingleTrialCov } from '../../data/erpcoreSource';
import { decodeAverages } from '../../data/erpcore';
import { column, grandAverageData, n170Operator, sampleAt } from '../../../components/demos/source/mnReal';
import { absArgmax } from '../../../components/demos/source/mnShared';
import { samplesResult, whitenedGfp, meanOver } from '../../../components/demos/source/ncSim';
const root = resolve(__dirname, '../../../..');
const buf = (n: string) => { const b = readFileSync(resolve(root, 'public/data', n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const js = (n: string) => JSON.parse(readFileSync(resolve(root, 'public/data', n), 'utf8'));
it('explore7', () => {
  const b = decodeBaseline(js('erpcore_n170_baseline.json'), buf('erpcore_n170_baseline.bin'));
  console.log('epochs', b.epochs.length, 'nt', b.meta.n_times);
  for (const k of [1, 2, 3, 5, 8, 10, 20, 40, 72]) for (const m of ['empirical', 'ledoit_wolf', 'shrunk'] as const) {
    const r = samplesResult(b, k, m);
    const v = Array.from(r.variance); const mean = v.reduce((a, c) => a + c, 0) / v.length;
    console.log(`k=${k} n=${r.nSamples} ${m}: alpha ${r.est.shrinkage?.toFixed(4)} meanVar ${mean.toFixed(2)} maxVar ${Math.max(...v).toFixed(1)} minVar ${Math.min(...v).toFixed(2)} loglik ${r.loglik.toFixed(2)} eigmin ${r.eig[26].toExponential(2)} refmin ${r.refEig[26].toExponential(2)}`);
  }
  const mesh = decodeMesh(js('src_mesh.json'), buf('src_mesh.bin'));
  const nc = decodeNoiseCov(js('erpcore_n170_noisecov.json'), buf('erpcore_n170_noisecov.bin'));
  const lf = pickMontage(decodeLeadfield(js('src_lf_fixed.json'), buf('src_lf_fixed.bin')), nc.meta.channels);
  const avg = decodeAverages(js('erpcore_n170.json'), new Int16Array(buf('erpcore_n170.bin')));
  const S = nc.meta.subjects.length;
  for (const contrast of ['diff', 'faces'] as const) {
    const data = grandAverageData(avg, contrast);
    const Cga = grandAverageNoiseCov(nc, contrast);
    const Cbar = meanSingleTrialCov(nc);
    let tr1 = 0, tr2 = 0; for (let i = 0; i < 28; i++) { tr1 += Cga[i * 29]; tr2 += Cbar[i * 29]; }
    console.log(contrast, 'ratio single/GA', (tr2 / tr1).toFixed(1));
    for (const [name, scale] of [['correct', 1], ['forgot S', S], ['single trial', tr2 / tr1], ['x0.1', 0.1]] as const) {
      const C = Cga.map((v) => v * scale);
      const g = whitenedGfp(C, data);
      const b0 = sampleAt(avg, -199), b1 = sampleAt(avg, 0);
      const inv = n170Operator(lf, nc, contrast, 'dSPM', scale);
      const t = sampleAt(avg, 129); const est = inv.apply(column(data, t)); const p = absArgmax(est);
      let gmax = 0, gt = 0; for (let i = 0; i < g.length; i++) if (g[i] > gmax) { gmax = g[i]; gt = i; }
      console.log(`  ${name}: baseline GFPw ${meanOver(g, b0, b1).toFixed(3)} at129 ${g[t].toFixed(2)} max ${gmax.toFixed(2)}@${((avg.meta.tmin + gt / 256) * 1000).toFixed(0)} dSPM peak ${p} ${vertexPlace(mesh, p)} ${est[p].toFixed(2)}`);
    }
  }
});
