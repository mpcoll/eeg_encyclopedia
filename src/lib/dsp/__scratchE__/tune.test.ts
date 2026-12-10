import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, vertexPlace, vertexDistance } from '../../data/sourceModel';
import { labelCentre } from '../../../components/demos/source/bfShared';
import { backgroundNoiseCov, twoSourceCov } from '../beamformer';
import { filterPower, makeLcmv, makeMinNorm } from '../inverse';
const root = resolve(__dirname, '../../../..');
const rd = (p: string) => { const b = readFileSync(resolve(root, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
it('tune', () => {
  const lf0 = decodeLeadfield(JSON.parse(readFileSync(resolve(root, 'public/data/src_lf_fixed.json'), 'utf8')), rd('public/data/src_lf_fixed.bin'));
  const mesh = decodeMesh(JSON.parse(readFileSync(resolve(root, 'public/data/src_mesh.json'), 'utf8')), rd('public/data/src_mesh.bin'));
  const lf = pickMontage(lf0, '64');
  const gain = { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc };
  const n = lf.nChan;
  const a = labelCentre(mesh, 'transversetemporal', 'lh'), b = labelCentre(mesh, 'transversetemporal', 'rh');
  console.log('src', a, b, vertexPlace(mesh, a), vertexPlace(mesh, b));
  const col = (j: number) => Array.from({ length: n }, (_, c) => lf.G[c * lf.nSrc + j]);
  const ga = col(a), gb = col(b);
  console.log('|g|', Math.hypot(...ga), Math.hypot(...gb));
  const N = backgroundNoiseCov(gain, 200, 3, 1);
  let tr = 0; for (let i = 0; i < n; i++) tr += N[i * n + i]; console.log('noise rms', Math.sqrt(tr / n));
  for (const amp of [10, 20]) for (const rho of [0, 0.5, 0.8, 0.95, 1]) {
    const C = twoSourceCov(ga, gb, amp, amp, rho, N);
    const t0 = performance.now();
    const inv = makeLcmv(gain, C, N, { reg: 0.05 });
    const P = filterPower(inv, C); const Pn = filterPower(inv, N);
    const db = P.map((p, j) => 10 * Math.log10(p / Pn[j]));
    let k = 0; for (let j = 0; j < db.length; j++) if (db[j] > db[k]) k = j;
    console.log(amp, rho, (performance.now() - t0).toFixed(0) + 'ms', 'dB at a,b', db[a].toFixed(2), db[b].toFixed(2), 'max', db[k].toFixed(2), vertexPlace(mesh, k), (Math.min(vertexDistance(mesh, k, a), vertexDistance(mesh, k, b)) * 100).toFixed(1) + 'cm');
  }
  for (const [lab, hemi] of [['precentral', 'lh'], ['insula', 'lh'], ['superiorfrontal','rh']] as const) {
    const v = labelCentre(mesh, lab, hemi); const gv = col(v);
    for (const ns of [0, 2000, 300, 80]) for (const reg of [0, 0.05, 0.5]) for (const wn of ['unit-noise-gain', 'unit-gain'] as const) {
      const C = twoSourceCov(gv, gv.map(() => 0), 20, 0, 0, N, ns || undefined, 5);
      const inv = makeLcmv(gain, C, N, { reg, weightNorm: wn });
      const P = filterPower(inv, C); const Pn = filterPower(inv, N);
      const val = wn === 'unit-gain' ? P : P.map((p, j) => 10 * Math.log10(p / Pn[j]));
      let k = 0; for (let j = 0; j < val.length; j++) if (val[j] > val[k]) k = j;
      console.log(lab, ns, reg, wn, 'peak', vertexPlace(mesh, k), (vertexDistance(mesh, k, v) * 100).toFixed(1) + 'cm', 'val@src', val[v].toFixed(2), 'max', val[k].toFixed(2));
    }
  }
}, 60000);
