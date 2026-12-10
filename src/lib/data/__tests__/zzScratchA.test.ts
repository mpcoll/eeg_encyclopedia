import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, nearestElectrodeDistance, radialCosine, vertexPlace, leadfieldColumn } from '../sourceModel';
import { presetVertices, columnNorms } from '../../../components/demos/source/SSLeadfieldExplorer';
import { dipoleCurve, patchCurves, RADII, NS, cancellationIndex } from '../../../components/demos/source/SSCancellation';
import { tangentBasis } from '../../../components/demos/source/SSOrientation';

const root = resolve(__dirname, '../../../..');
function pair(name: string) {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const b = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}
it('numbers', () => {
  const mesh = decodeMesh(...pair('src_mesh'));
  const fixed = decodeLeadfield(...pair('src_lf_fixed'));
  const free = decodeLeadfield(...pair('src_lf_free'));
  const lf = pickMontage(fixed, '64');
  const pr = presetVertices(mesh, lf);
  console.log('presets', pr);
  for (const m of ['19', '32', '64', 'all'] as const) {
    const l = pickMontage(fixed, m);
    const n = columnNorms(l);
    const s = Float64Array.from(n).sort();
    const med = s[Math.floor(n.length / 2)];
    for (const [k, v] of Object.entries(pr)) {
      const col = Float64Array.from({ length: l.nChan }, (_, c) => l.G[c * l.nSrc + v] * 10);
      let p = 0, pc = '';
      col.forEach((x, i) => { if (Math.abs(x) > Math.abs(p)) { p = x; pc = l.channels[i]; } });
      const ang = (Math.acos(Math.min(1, Math.abs(radialCosine(mesh, v)))) * 180) / Math.PI;
      console.log(m, k, v, vertexPlace(mesh, v), 'ang', ang.toFixed(1), 'dist', (nearestElectrodeDistance(mesh, v, l.channels) * 1000).toFixed(1), 'peak', p.toFixed(3), pc, 'rel', (n[v] / med).toFixed(3));
    }
    const q = (pp: number) => s[Math.floor(pp * (n.length - 1))] / med;
    const dist = Array.from({ length: 5124 }, (_, v) => nearestElectrodeDistance(mesh, v, l.channels));
    const ln = Array.from(n, Math.log);
    const mx = ln.reduce((a, b) => a + b) / 5124, my = dist.reduce((a, b) => a + b) / 5124;
    let sxy = 0, sxx = 0, syy = 0;
    for (let v = 0; v < 5124; v++) { sxy += (ln[v] - mx) * (dist[v] - my); sxx += (ln[v] - mx) ** 2; syy += (dist[v] - my) ** 2; }
    console.log(m, 'depth p10', q(0.1).toFixed(3), 'p90', q(0.9).toFixed(3), 'min', (s[0] / med).toFixed(3), 'max', (s[5123] / med).toFixed(3), 'r', (sxy / Math.sqrt(sxx * syy)).toFixed(3));
  }
  // orientation default
  const fl = pickMontage(free, '64');
  let best = 0, bd = Infinity;
  mesh.ico3.forEach((u, k) => { const d = (mesh.pos[3*u]-mesh.pos[3*1635])**2+(mesh.pos[3*u+1]-mesh.pos[3*1635+1])**2+(mesh.pos[3*u+2]-mesh.pos[3*1635+2])**2; if (d < bd) { bd = d; best = k; } });
  for (const [tilt, az] of [[90, 0], [45, 90], [30, 180]]) {
    const v = mesh.ico3[best];
    const nn: [number, number, number] = [mesh.normals[3*v], mesh.normals[3*v+1], mesh.normals[3*v+2]];
    const [t1, t2] = tangentBasis(nn);
    const th = tilt * Math.PI / 180, ph = az * Math.PI / 180;
    const o = [0,1,2].map(i => Math.cos(th)*nn[i] + Math.sin(th)*(Math.cos(ph)*t1[i]+Math.sin(ph)*t2[i])) as [number, number, number];
    const a = leadfieldColumn(fl, best, nn), b = leadfieldColumn(fl, best, o);
    let ab = 0, aa = 0, bb = 0; for (let i = 0; i < a.length; i++) { ab += a[i]*b[i]; aa += a[i]**2; bb += b[i]**2; }
    console.log('orient k', best, v, tilt, az, 'r', (ab/Math.sqrt(aa*bb)).toFixed(3), 'ratio', Math.sqrt(bb/aa).toFixed(3), vertexPlace(mesh, v));
  }
  let t0 = Date.now();
  const dc = dipoleCurve(lf);
  console.log('dipole curve', NS.map((n, i) => `${n}:${dc[i].toFixed(3)}`).join(' '), Date.now() - t0, 'ms');
  t0 = Date.now();
  const pc = patchCurves(mesh, lf, mesh.ico3);
  const mean = RADII.map((_, ri) => pc.reduce((s, c) => s + c[ri], 0) / pc.length);
  console.log('patch curve', [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50].map(r => `${r}:${mean[r-1].toFixed(3)}`).join(' '), Date.now() - t0, 'ms');
  void cancellationIndex;
}, 60000);
import { writeFileSync } from 'node:fs';
import { leadfieldCode, depthCode, orientationCode, cancellationCode } from '../../../components/demos/source/code/sourceSpace';
import { geodesicDistances, vertexAreas } from '../sourceModel';
it('code', () => {
  const d = '/tmp/claude-0/s/893837794733/scratchpad/src/A/py/';
  writeFileSync(d + 'lf64.py', leadfieldCode({ montage: '64', vertex: 1635 }));
  writeFileSync(d + 'lf19.py', leadfieldCode({ montage: '19', vertex: 838 }));
  writeFileSync(d + 'depth64.py', depthCode({ montage: '64' }));
  writeFileSync(d + 'depth19.py', depthCode({ montage: '19' }));
  writeFileSync(d + 'orient.py', orientationCode({ k: 268, tilt: 45, az: 90 }));
  writeFileSync(d + 'cdip.py', cancellationCode({ mode: 'dipoles', centre: 1635, radius: 10 }));
  writeFileSync(d + 'cpatch.py', cancellationCode({ mode: 'patch', centre: 1635, radius: 10 }));
  const mesh = decodeMesh(...pair('src_mesh'));
  const lf = pickMontage(decodeLeadfield(...pair('src_lf_fixed')), '64');
  const dist = geodesicDistances(mesh, 1635, 0.01);
  const area = vertexAreas(mesh);
  const v: number[] = []; dist.forEach((x, i) => { if (x <= 0.01) v.push(i); });
  const n = columnNorms(lf);
  const r = cancellationIndex(lf, n, v, v.map(j => area[j] * 1e6 * 0.5));
  console.log('patch1635', v.length, (v.reduce((s, j) => s + area[j], 0) * 1e6).toFixed(1), r.ic.toFixed(3), Math.max(...Array.from(r.map, Math.abs)).toFixed(2));
});
