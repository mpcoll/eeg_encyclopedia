import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, nearestElectrodeDistance, leadfieldColumn, vertexPlace, geodesicDistances, vertexAreas, radialCosine } from '../sourceModel';
import { columnNorms } from '../../../components/demos/source/SSLeadfieldExplorer';
import { dipoleCurve, patchCurves, RADII, NS, cancellationIndex } from '../../../components/demos/source/SSCancellation';
import { tangentBasis } from '../../../components/demos/source/SSOrientation';
import { fmt } from '../../../components/demos/ui';
import { gaussian, rng } from '../../dsp/random';

const root = resolve(__dirname, '../../../..');
function pair(name: string) {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const b = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}
it('display', () => {
  const mesh = decodeMesh(...pair('src_mesh'));
  const fixed = decodeLeadfield(...pair('src_lf_fixed'));
  const free = decodeLeadfield(...pair('src_lf_free'));
  const out: string[] = [];
  for (const m of ['19', '32', '64', 'all'] as const) {
    const l = pickMontage(fixed, m);
    const n = columnNorms(l);
    const s = Float64Array.from(n).sort();
    const med = s[Math.floor(n.length / 2)];
    const q = (p: number) => s[Math.floor(p * (n.length - 1))] / med;
    out.push(`${m}: ${fmt(q(0.1), 2)}–${fmt(q(0.9), 2)} extremes ${fmt(s[0] / med, 2)} ${fmt(s[n.length - 1] / med, 2)} med ${med.toFixed(3)}`);
    for (const v of [1635, 1253, 838]) {
      const col = Float64Array.from({ length: l.nChan }, (_, c) => l.G[c * l.nSrc + v] * 10);
      let p = 0, pc = '';
      col.forEach((x, i) => { if (Math.abs(x) > Math.abs(p)) { p = x; pc = l.channels[i]; } });
      const ang = (Math.acos(Math.min(1, Math.abs(radialCosine(mesh, v)))) * 180) / Math.PI;
      out.push(`  v${v} ${vertexPlace(mesh, v)} ang ${fmt(ang, 0)} dist ${fmt(nearestElectrodeDistance(mesh, v, l.channels) * 1000, 0)} peak ${fmt(p, 2)} ${pc} rel ${fmt(n[v] / med, 2)}`);
    }
  }
  const fl = pickMontage(free, '64');
  const orient = (k: number, tilt: number, az: number) => {
    const v = mesh.ico3[k];
    const nn: [number, number, number] = [mesh.normals[3*v], mesh.normals[3*v+1], mesh.normals[3*v+2]];
    const [t1, t2] = tangentBasis(nn);
    const th = tilt * Math.PI / 180, ph = az * Math.PI / 180;
    const o = [0,1,2].map(i => Math.cos(th)*nn[i] + Math.sin(th)*(Math.cos(ph)*t1[i]+Math.sin(ph)*t2[i])) as [number, number, number];
    const a = leadfieldColumn(fl, k, nn), b = leadfieldColumn(fl, k, o);
    let ab = 0, aa = 0, bb = 0; for (let i = 0; i < a.length; i++) { ab += a[i]*b[i]; aa += a[i]**2; bb += b[i]**2; }
    return `k${k} ${vertexPlace(mesh, v)} tilt ${tilt} az ${az}: r ${fmt(ab/Math.sqrt(aa*bb), 2)} ratio ${fmt(Math.sqrt(bb/aa), 2)}`;
  };
  for (const [t, a] of [[90, 0], [90, 90], [90, 180], [90, 270], [20, 0], [20, 90], [45, 0], [45, 90], [30, 0]]) out.push(orient(268, t, a));
  // tangential source as ico3? find ico3 index nearest 1253
  let best = 0, bd = Infinity;
  mesh.ico3.forEach((u, k) => { const d = (mesh.pos[3*u]-mesh.pos[3*1253])**2+(mesh.pos[3*u+1]-mesh.pos[3*1253+1])**2+(mesh.pos[3*u+2]-mesh.pos[3*1253+2])**2; if (d < bd) { bd = d; best = k; } });
  for (const [t, a] of [[90, 0], [90, 90], [20, 0]]) out.push(orient(best, t, a));
  const lf = pickMontage(fixed, '64');
  const dc = dipoleCurve(lf);
  out.push('dip ' + NS.map((n, i) => `${n}:${fmt(dc[i], 2)}`).join(' '));
  const norms = columnNorms(lf);
  for (const n of [1, 2, 5, 10, 50, 500, 5124]) {
    const rand = rng(1000 + n);
    const perm = new Int32Array(5124);
    for (let i = 0; i < 5124; i++) perm[i] = i;
    const gauss = gaussian(rand);
    const idx: number[] = [], qq: number[] = [];
    for (let i = 0; i < n; i++) { const j = i + Math.floor(rand() * (5124 - i)); [perm[i], perm[j]] = [perm[j], perm[i]]; idx.push(perm[i]); qq.push(10 * gauss()); }
    const r = cancellationIndex(lf, norms, idx, qq);
    out.push(`example n=${n}: IC ${fmt(r.ic, 2)} pct ${Math.round(100 * (1 - r.ic))} max ${fmt(Math.max(...Array.from(r.map, Math.abs)), 2)}`);
  }
  const pc = patchCurves(mesh, lf, mesh.ico3);
  const mean = RADII.map((_, ri) => pc.reduce((s, c) => s + c[ri], 0) / pc.length);
  out.push('patch mean ' + [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50].map(r => `${r}:${fmt(mean[r-1], 2)}`).join(' '));
  const area = vertexAreas(mesh);
  for (const [c, r] of [[1253, 5], [1253, 10], [1253, 20], [1253, 30], [1253, 50], [1635, 10]]) {
    const d = geodesicDistances(mesh, c, r / 1000);
    const v: number[] = []; d.forEach((x, i) => { if (x <= r / 1000) v.push(i); });
    const res = cancellationIndex(lf, norms, v, v.map(j => area[j] * 1e6 * 0.5));
    out.push(`patch c${c} r${r}: ${v.length} src ${Math.round(v.reduce((s, j) => s + area[j], 0) * 1e6)} mm2 IC ${fmt(res.ic, 2)} pct ${Math.round(100*(1-res.ic))} max ${fmt(Math.max(...Array.from(res.map, Math.abs)), 2)}`);
  }
  console.log(out.join('\n'));
}, 60000);
