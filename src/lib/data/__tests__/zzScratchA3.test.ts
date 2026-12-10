import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeHeadModels, decodeMesh, nearestIco3, vertexPlace } from '../sourceModel';
import { columnOf, corr, norm } from '../../../components/demos/source/HMModelMaps';
import { fitStats, nearestFitted } from '../../../components/demos/source/HMWrongModel';
import { fmt } from '../../../components/demos/ui';

const root = resolve(__dirname, '../../../..');
function pair(name: string) {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const b = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}
it('hm', () => {
  const mesh = decodeMesh(...pair('src_mesh'));
  const hm = decodeHeadModels(...pair('src_headmodels'));
  const out: string[] = [];
  for (const v of [1635, 1253, 838]) {
    const k = nearestIco3(mesh, v);
    const ref = columnOf(hm.G.bem25, 64, 1284, k).map((x) => x * 10);
    const row = (['sphere', 'bem15', 'bem25', 'bem50', 'bem80'] as const).map((m) => {
      const a = columnOf(hm.G[m], 64, 1284, k).map((x) => x * 10);
      let p = 0, ch = '';
      a.forEach((x, i) => { if (Math.abs(x) > Math.abs(p)) { p = x; ch = hm.channels[i]; } });
      return `${m}: ${fmt(p, 2)} ${ch} x${fmt(norm(a) / norm(ref), 2)} r${fmt(corr(a, ref), 3)}`;
    });
    out.push(`k${k} ${vertexPlace(mesh, mesh.ico3[k])}: ${row.join(' | ')}`);
  }
  for (const p of hm.pairs) {
    const s = fitStats(hm, mesh.pos, mesh.ico3, p);
    const sel = nearestFitted(hm, mesh.pos, mesh.ico3)[nearestIco3(mesh, 1253)];
    out.push(`${p}: mean ${fmt(s.mean, 2)} median ${fmt(s.median, 2)} max ${fmt(s.max, 2)} outward ${Math.round(100 * s.outward)}% radial ${fmt(s.radial, 2)} gof ${fmt(s.gof, 3)} sel ${fmt(s.err[sel], 2)} at ${vertexPlace(mesh, mesh.ico3[hm.fitIdx[sel]])} k${hm.fitIdx[sel]}`);
  }
  console.log(out.join('\n'));
});
