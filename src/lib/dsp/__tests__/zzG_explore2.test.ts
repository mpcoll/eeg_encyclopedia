import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeMesh, decodeLeadfield, pickMontage } from '../../data/sourceModel';
import { decodeAverages } from '../../data/erpcore';
import { makeMinNorm } from '../inverse';
import { allLabels, labelSignFlip, extractRoi, ico3Adjacency, clusterTest1samp, tQuantile } from '../sourceAnalysis';
import { prepareN170, applyRows } from '../../../components/demos/source/saShared';

const root = resolve(__dirname, '../../../..');
const rd = (p: string) => { const b = readFileSync(resolve(root, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const mesh = decodeMesh(JSON.parse(readFileSync(resolve(root, 'public/data/src_mesh.json'), 'utf8')), rd('public/data/src_mesh.bin'));
const lfAll = decodeLeadfield(JSON.parse(readFileSync(resolve(root, 'public/data/src_lf_fixed.json'), 'utf8')), rd('public/data/src_lf_fixed.bin'));
const avg = decodeAverages(JSON.parse(readFileSync(resolve(root, 'public/data/erpcore_n170.json'), 'utf8')), new Int16Array(rd('public/data/erpcore_n170.bin')));
const lname = (v: number) => `${mesh.labelNames[mesh.label[v]] ?? 'none'}-${mesh.hemi[v] ? 'rh' : 'lh'}`;

it('explore2', () => {
  const N = prepareN170(avg);
  const lf = pickMontage(lfAll, N.channels);
  const ti = Array.from(N.times).map((t, i) => [t, i] as const).filter(([t]) => t * 1000 >= N.window[0] && t * 1000 <= N.window[1]).map(([, i]) => i);
  const rows3 = Array.from(mesh.ico3);
  const adj = ico3Adjacency(mesh);
  for (const meth of ['MNE', 'dSPM', 'sLORETA', 'eLORETA'] as const) {
    const op = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, N.noiseCov, meth);
    const absWin = (x: Float64Array[], rows: number[]) => applyRows(op, rows, ti.map(() => null as any).length ? x.map((r) => Float64Array.from(ti, (i) => r[i])) : x).map((r) => r.reduce((a, b) => a + Math.abs(b), 0) / r.length);
    const all = Array.from({ length: mesh.nVertices }, (_, v) => v);
    const gf = absWin(N.grand[0], all); const gc = absWin(N.grand[1], all);
    const d = gf.map((v, k) => v - gc[k]);
    const order = all.slice().sort((a, b) => d[b] - d[a]);
    console.log(meth, 'abs diff top', order.slice(0, 6).map((v) => `${lname(v)} ${d[v].toFixed(2)}`).join('; '));
    const labTot = new Map<string, number>(); for (const v of order.slice(0, 100)) labTot.set(lname(v), (labTot.get(lname(v)) ?? 0) + 1);
    console.log('   top100 labels', [...labTot].sort((a, b) => b[1] - a[1]).slice(0, 8).map(([k, n]) => `${k}:${n}`).join(' '));
    const X = N.data[0].map((s, i) => { const f = absWin(s, rows3); const c = absWin(N.data[1][i], rows3); return Float64Array.from(f, (v, k) => v - c[k]); });
    for (const p of [0.01, 0.001]) {
      const res = clusterTest1samp(X, { threshold: tQuantile(p, X.length - 1), adjacency: adj, nPermutations: 1000, seed: 1 });
      const sig = res.clusters.map((c, i) => ({ c, p: res.pvals[i] })).filter((x) => x.p < 0.05);
      console.log('   p', p, 'sig', sig.map((x) => `${x.c.idx.length}v ${x.c.stat.toFixed(0)} p${x.p} peak ${lname(mesh.ico3[x.c.idx.reduce((a, k) => Math.abs(res.t[k]) > Math.abs(res.t[a]) ? k : a, x.c.idx[0])])} nlab ${new Set(x.c.idx.map((k) => lname(mesh.ico3[k]))).size}`).join('; '));
    }
  }
});
