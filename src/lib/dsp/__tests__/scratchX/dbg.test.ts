import { it } from 'vitest';
import { readFileSync, appendFileSync } from 'node:fs';
import { decodeAverages } from '../../../data/erpcore';
import { clusterTest, timeAdjacency, toGraph } from '../../tfce';
import { tQuantile } from '../../sourceAnalysis';
const log = (...a: unknown[]) => appendFileSync('/tmp/claude-0/s/893837794733/scratchpad/st/X/dbg.txt', a.join(' ') + '\n');
it('dbg', () => {
  const meta = JSON.parse(readFileSync(`public/data/erpcore_n170.json`, 'utf8'));
  const buf = readFileSync(`public/data/erpcore_n170.bin`);
  const avg = decodeAverages(meta, new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2));
  const c = meta.channels_mne.indexOf('PO8');
  const X = avg.data[0].map((s, k) => Float64Array.from(s[c], (v, t) => v - avg.data[1][k][c][t]));
  const thr = tQuantile(0.975, X.length - 1);
  const r = clusterTest(X, toGraph(timeAdjacency(256)), thr, { tail: 0, nPermutations: 1000, seed: 1 });
  log('thr', thr, 'masses', r.clusters.map((c) => c.mass.toFixed(1)).join(' '), 'p', Array.from(r.p).map((v) => v.toFixed(3)).join(' '));
  const s = Float64Array.from(r.H0).map(Math.abs).sort();
  log('H0 95', s[949], 'H0 first', Array.from(r.H0.slice(0, 10)).map((v) => v.toFixed(1)).join(' '));
});
