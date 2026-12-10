import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeBaseline } from '../../data/erpcoreSource';
import { samplesResult } from '../../../components/demos/source/ncSim';
const root = resolve(__dirname, '../../../..');
const buf = (n: string) => { const b = readFileSync(resolve(root, 'public/data', n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const js = (n: string) => JSON.parse(readFileSync(resolve(root, 'public/data', n), 'utf8'));
it('e14', () => {
  const b = decodeBaseline(js('erpcore_n170_baseline.json'), buf('erpcore_n170_baseline.bin'));
  console.log('META', JSON.stringify(b.meta).slice(0, 300));
  for (const k of [1, 2, 3, 5, 10, 20, 72]) for (const m of ['empirical', 'ledoit_wolf', 'shrunk'] as const) {
    const r = samplesResult(b, k, m); const v = Array.from(r.variance); const mean = v.reduce((a, c) => a + c, 0) / v.length;
    const e = Array.from(r.eig); 
    console.log('K', k, m, r.nSamples, 'alpha', r.est.shrinkage?.toFixed(4), 'mean', mean.toFixed(2), 'max', Math.max(...v).toFixed(2), 'min', Math.min(...v).toFixed(2), 'll', r.loglik.toFixed(2), 'eigmin', Math.min(...e).toFixed(3), 'refmin', Math.min(...Array.from(r.refEig)).toFixed(3), 'eigmax', Math.max(...e).toFixed(1), 'refmax', Math.max(...Array.from(r.refEig)).toFixed(1));
  }
});
