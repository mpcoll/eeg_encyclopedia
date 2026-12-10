import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeMesh, decodeLeadfield, pickMontage, simulateScalp } from '../../data/sourceModel';
import { makeMinNorm } from '../inverse';
import { allLabels, labelSignFlip, extractRoi } from '../sourceAnalysis';
import { identityCov, bump, applyRows, patchAround } from '../../../components/demos/source/saShared';

const root = resolve(__dirname, '../../../..');
const rd = (p: string) => { const b = readFileSync(resolve(root, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const mesh = decodeMesh(JSON.parse(readFileSync(resolve(root, 'public/data/src_mesh.json'), 'utf8')), rd('public/data/src_mesh.bin'));
const lfAll = decodeLeadfield(JSON.parse(readFileSync(resolve(root, 'public/data/src_lf_fixed.json'), 'utf8')), rd('public/data/src_lf_fixed.bin'));
const labels = allLabels(mesh);

it('explore3', () => {
  const lf = pickMontage(lfAll, '64');
  const op = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, identityCov(64), 'dSPM');
  const times = Float64Array.from({ length: 200 }, (_, i) => -0.1 + i / 250);
  const tc = bump(times, 0.15, 0.025, 1);
  for (const [name, h] of [['precentral', 0], ['fusiform', 1], ['superiortemporal', 0], ['lateraloccipital', 1], ['postcentral', 0], ['insula', 0], ['supramarginal', 1]] as const) {
    const lab = labels.find((l) => l.name === name && l.hemi === h)!;
    const flip = labelSignFlip(mesh.normals, lab.verts);
    for (const area of ['label', 'patch'] as const) {
      // centre: label vertex with max sulc magnitude? pick middle vertex by position centroid
      let cx = 0, cy = 0, cz = 0; for (const v of lab.verts) { cx += mesh.pos[3*v]; cy += mesh.pos[3*v+1]; cz += mesh.pos[3*v+2]; }
      const n = lab.verts.length; cx /= n; cy /= n; cz /= n;
      let c = lab.verts[0], bd = 1e9; for (const v of lab.verts) { const d = (mesh.pos[3*v]-cx)**2+(mesh.pos[3*v+1]-cy)**2+(mesh.pos[3*v+2]-cz)**2; if (d < bd) { bd = d; c = v; } }
      const act = area === 'label' ? lab.verts : patchAround(mesh.pos, mesh.hemi, c, 0.01).filter((v) => mesh.label[v] === mesh.label[c]);
      const dens = 1 / act.length * 50; // total 50 nA·m spread
      const { data } = simulateScalp(lf, act.map((v) => ({ index: v, amplitude: Float64Array.from(tc, (x) => x * dens) })), { snr: 3, seed: 2 });
      const rows = applyRows(op, lab.verts, data);
      const ti = 63; // 152 ms
      const pos = rows.filter((r) => r[ti] > 0).length;
      const out = (['mean', 'mean_flip', 'pca_flip', 'max'] as const).map((m) => {
        const e = extractRoi(rows, flip, m);
        let r = 0, sa = 0, sb = 0; for (let t = 0; t < e.length; t++) { r += e[t]*tc[t]; sa += e[t]**2; sb += tc[t]**2; }
        return `${m} ${e[ti].toFixed(2)} r${(r/Math.sqrt(sa*sb)).toFixed(2)}`;
      });
      console.log(name, h, area, act.length, 'of', n, 'flip-', Array.from(flip).filter((x)=>x<0).length, 'est>0', pos, out.join(' | '));
    }
  }
});
