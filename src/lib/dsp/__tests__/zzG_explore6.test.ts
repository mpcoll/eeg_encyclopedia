import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeMesh, decodeLeadfield, pickMontage, vertexDistance, simulateScalp } from '../../data/sourceModel';
import { decodeAverages } from '../../data/erpcore';
import { makeMinNorm } from '../inverse';
import { allLabels, ico3Adjacency, clusterTest1samp, tQuantile } from '../sourceAnalysis';
import { prepareN170, applyRows } from '../../../components/demos/source/saShared';
import { labelCentre } from '../../../components/demos/source/REModes';
import { gaussian, rng } from '../random';

const root = resolve(__dirname, '../../../..');
const rd = (p: string) => { const b = readFileSync(resolve(root, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const mesh = decodeMesh(JSON.parse(readFileSync(resolve(root, 'public/data/src_mesh.json'), 'utf8')), rd('public/data/src_mesh.bin'));
const lfAll = decodeLeadfield(JSON.parse(readFileSync(resolve(root, 'public/data/src_lf_fixed.json'), 'utf8')), rd('public/data/src_lf_fixed.bin'));
const avg = decodeAverages(JSON.parse(readFileSync(resolve(root, 'public/data/erpcore_n170.json'), 'utf8')), new Int16Array(rd('public/data/erpcore_n170.bin')));
const lname = (v: number) => `${mesh.labelNames[mesh.label[v]] ?? 'none'}-${mesh.hemi[v] ? 'rh' : 'lh'}`;

it('explore6', () => {
  const N = prepareN170(avg);
  const lf = pickMontage(lfAll, N.channels);
  const op = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, N.noiseCov, 'dSPM');
  const ico3 = Array.from(mesh.ico3);
  const adj = ico3Adjacency(mesh);
  const labels = allLabels(mesh);
  // true source: ico3 vertex nearest to centre of rh lateraloccipital? try a few
  for (const [ln, h] of [['superiorparietal', 1], ['fusiform', 1]] as const) {
    const c4 = labelCentre(mesh, labels.find((l) => l.name === ln && l.hemi === h)!.verts);
    const k0 = ico3.reduce((b, v, k) => (vertexDistance(mesh, v, c4) < vertexDistance(mesh, ico3[b], c4) ? k : b), 0);
    const v0 = ico3[k0];
    for (const nS of [12, 24, 48]) for (const jitter of [0, 0.01]) for (const amp of [10, 20]) {
      const r = rng(5); const g = gaussian(r);
      const X: Float64Array[] = [];
      for (let s = 0; s < nS; s++) {
        let v = v0;
        if (jitter > 0) { const cand = ico3.filter((u) => mesh.hemi[u] === mesh.hemi[v0] && vertexDistance(mesh, u, v0) <= jitter); v = cand[Math.floor(r() * cand.length)]; }
        const a = amp * (1 + 0.5 * g());
        const { data } = simulateScalp(lf, [{ index: v, amplitude: a }], { snr: Infinity });
        // noise from covariance: use simulateScalp with noise cov and given scale: simpler manual
        const { noise } = simulateScalp(lf, [{ index: v, amplitude: 1 }], { snr: 1, noise: N.noiseCov, seed: 100 + s });
        // rescale noise to have covariance N.noiseCov (simulateScalp scales to snr) -> undo: compute its RMS vs expected
        let pn = 0; for (const row of noise) pn += row[0] ** 2; 
        let tr = 0; for (let c = 0; c < lf.nChan; c++) tr += N.noiseCov[c * lf.nChan + c];
        void pn; void tr;
        const x = data.map((row, c) => [row[0] + noise[c][0] * Math.sqrt(tr / Math.max(pn, 1e-12))]);
        X.push(Float64Array.from(applyRows(op, ico3, x), (q) => q[0]));
      }
      const res = clusterTest1samp(X, { threshold: tQuantile(0.01, nS - 1), adjacency: adj, nPermutations: 500, seed: 1 });
      const sig = res.clusters.map((c, i) => ({ c, p: res.pvals[i] })).filter((x) => x.p < 0.05);
      const vs = sig.flatMap((x) => x.c.idx);
      const maxd = vs.length ? Math.max(...vs.map((k) => vertexDistance(mesh, ico3[k], v0))) * 100 : 0;
      const hit = vs.includes(k0);
      console.log(ln, h, 'nS', nS, 'jit', jitter, 'amp', amp, 'sig clusters', sig.length, 'verts', vs.length, 'contains true', hit, 'max dist cm', maxd.toFixed(1), 'labels', new Set(vs.map((k) => lname(ico3[k]))).size);
    }
  }
});
