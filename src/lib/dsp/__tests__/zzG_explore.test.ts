import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeMesh, decodeLeadfield, pickMontage, pickSources, simulateScalp, labelVertices } from '../../data/sourceModel';
import { decodeAverages } from '../../data/erpcore';
import { makeMinNorm } from '../inverse';
import { allLabels, labelSignFlip, extractRoi, ico3Adjacency, clusterTest1samp, tQuantile, ttest1samp } from '../sourceAnalysis';
import { prepareN170, identityCov, bump, patchAround, applyRows } from '../../../components/demos/source/saShared';

const root = resolve(__dirname, '../../../..');
const rd = (p: string) => { const b = readFileSync(resolve(root, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const mesh = decodeMesh(JSON.parse(readFileSync(resolve(root, 'public/data/src_mesh.json'), 'utf8')), rd('public/data/src_mesh.bin'));
const lfAll = decodeLeadfield(JSON.parse(readFileSync(resolve(root, 'public/data/src_lf_fixed.json'), 'utf8')), rd('public/data/src_lf_fixed.bin'));
const avg = decodeAverages(JSON.parse(readFileSync(resolve(root, 'public/data/erpcore_n170.json'), 'utf8')), new Int16Array(rd('public/data/erpcore_n170.bin')));
const labels = allLabels(mesh);
const lname = (v: number) => `${mesh.labelNames[mesh.label[v]] ?? 'none'}-${mesh.hemi[v] ? 'rh' : 'lh'}`;

it('explore', () => {
  const N = prepareN170(avg);
  console.log('channels', N.channels.length, 'base', N.nBaselineSamples, 'window', N.window, 'cov diag mean', (N.channels.map((_, i) => N.noiseCov[i * 28 + i]).reduce((a, b) => a + b) / 28).toFixed(3));
  const lf = pickMontage(lfAll, N.channels);
  const t0 = Date.now();
  const op = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, N.noiseCov, 'dSPM');
  console.log('op ms', Date.now() - t0);
  const ti = Array.from(N.times).map((t, i) => [t, i] as const).filter(([t]) => t * 1000 >= N.window[0] && t * 1000 <= N.window[1]).map(([, i]) => i);
  const wm = (x: Float64Array[]) => x.map((r) => ti.reduce((a, i) => a + r[i], 0) / ti.length);
  for (const [nm, cond] of [['faces', 0], ['cars', 1]] as const) {
    const e = op.apply(wm(N.grand[cond]));
    let bi = 0; for (let v = 0; v < e.length; v++) if (Math.abs(e[v]) > Math.abs(e[bi])) bi = v;
    console.log(nm, 'peak', lname(bi), e[bi].toFixed(2));
  }
  const diff = wm(N.grand[0]).map((v, c) => v - wm(N.grand[1])[c]);
  const e = op.apply(diff);
  const order = Array.from(e.keys()).sort((a, b) => Math.abs(e[b]) - Math.abs(e[a]));
  console.log('diff top', order.slice(0, 8).map((v) => `${lname(v)} ${e[v].toFixed(2)}`).join('; '));
  // ROI time courses rh fusiform
  for (const L of ['fusiform', 'lateraloccipital', 'inferiortemporal']) for (const h of [0, 1]) {
    const lab = labels.find((l) => l.name === L && l.hemi === h)!;
    const flip = labelSignFlip(mesh.normals, lab.verts);
    const rows = applyRows(op, lab.verts, N.grand[0]);
    const rowsC = applyRows(op, lab.verts, N.grand[1]);
    const s = (['mean', 'mean_flip', 'pca_flip', 'max'] as const).map((m) => {
      const f = extractRoi(rows, flip, m); const c = extractRoi(rowsC, flip, m);
      let bi = 0; for (let t = 0; t < f.length; t++) if (N.times[t] > 0.08 && N.times[t] < 0.25 && Math.abs(f[t] - c[t]) > Math.abs(f[bi] - c[bi])) bi = t;
      return `${m}: d=${(f[bi] - c[bi]).toFixed(2)}@${Math.round(N.times[bi] * 1000)} f=${f[bi].toFixed(2)}`;
    });
    console.log(L, h, lab.verts.length, 'neg', Array.from(flip).filter((x) => x < 0).length, s.join(' | '));
  }
  // group stats on ico3
  const rows3 = Array.from(mesh.ico3);
  const X = N.data[0].map((s, i) => { const d = wm(s).map((v, c) => v - wm(N.data[1][i])[c]); const k = applyRows(op, rows3, d.map((v) => [v])); return Float64Array.from(k, (r) => r[0]); });
  const adj = ico3Adjacency(mesh);
  for (const p of [0.05, 0.01, 0.001]) {
    const thr = tQuantile(p, X.length - 1);
    const t1 = Date.now();
    const res = clusterTest1samp(X, { threshold: thr, adjacency: adj, nPermutations: 1000, seed: 1 });
    const sig = res.clusters.map((c, i) => ({ c, p: res.pvals[i] })).filter((x) => x.p < 0.05);
    console.log('p', p, 'thr', thr.toFixed(2), 'ms', Date.now() - t1, 'nclust', res.clusters.length, 'sig', sig.map((x) => `${x.c.idx.length}v stat ${x.c.stat.toFixed(0)} p ${x.p} labels ${[...new Set(x.c.idx.map((k) => lname(mesh.ico3[k])))].length} peak ${lname(mesh.ico3[x.c.idx.reduce((a, k) => Math.abs(res.t[k]) > Math.abs(res.t[a]) ? k : a, x.c.idx[0])])}`).join('; '));
  }
});

it('leakage', () => {
  for (const m of ['19', 'erpcore', '64', 'all'] as const) for (const meth of ['MNE', 'dSPM', 'sLORETA', 'eLORETA'] as const) {
    const lf = pickMontage(lfAll, m);
    const op = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, identityCov(lf.nChan), meth);
    const labs = labels.filter((l) => l.verts.length > 0);
    const flips = labs.map((l) => labelSignFlip(mesh.normals, l.verts));
    let correct = 0; let leakSum = 0; let n50 = 0;
    for (const L of labs) {
      const x = new Float64Array(lf.nChan);
      for (const v of L.verts) for (let c = 0; c < lf.nChan; c++) x[c] += lf.G[c * lf.nSrc + v];
      const e = op.apply(x);
      const vals = labs.map((l, k) => Math.abs(extractRoi(l.verts.map((v) => [e[v]]), flips[k], 'mean_flip')[0]));
      const self = vals[labs.indexOf(L)];
      const mx = Math.max(...vals);
      if (self === mx) correct++;
      n50 += vals.filter((v, k) => labs[k] !== L && v >= 0.5 * self).length;
    }
    console.log(m, meth, 'correct', correct, 'of', labs.length, 'mean # labels >=50% of self', (n50 / labs.length).toFixed(1));
  }
});
