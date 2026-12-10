import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { makeMinNorm, resolutionMetrics } from '../inverse';
import { decodeLeadfield, decodeMesh, pickMontage, pickSources } from '../../data/sourceModel';
const root = resolve(__dirname, '../../../..');
const buf = (n: string) => { const b = readFileSync(resolve(root, 'public/data', n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const js = (n: string) => JSON.parse(readFileSync(resolve(root, 'public/data', n), 'utf8'));
it('explore3', () => {
  const mesh = decodeMesh(js('src_mesh.json'), buf('src_mesh.bin'));
  const lf0 = decodeLeadfield(js('src_lf_fixed.json'), buf('src_lf_fixed.bin'));
  for (const mont of ['64', 'erpcore'] as const) {
    const lf = pickSources(pickMontage(lf0, mont), mesh.ico3);
    const n = lf.nSrc; const pos = new Float64Array(n * 3);
    for (let k = 0; k < n; k++) for (let d = 0; d < 3; d++) pos[3 * k + d] = mesh.pos[3 * mesh.ico3[k] + d];
    const gain = { G: lf.G, nChan: lf.nChan, nSrc: n };
    const C = new Float64Array(lf.nChan ** 2); for (let i = 0; i < lf.nChan; i++) C[i * lf.nChan + i] = 1;
    // depth proxy: gain norm terciles
    const gn = new Float64Array(n); for (let c = 0; c < lf.nChan; c++) for (let j = 0; j < n; j++) gn[j] += lf.G[c * n + j] ** 2;
    const sorted = [...gn].sort((a, b) => a - b); const t1 = sorted[Math.floor(n / 3)], t2 = sorted[Math.floor(2 * n / 3)];
    const all = Array.from({ length: n }, (_, i) => i);
    for (const [name, method, depth, l2] of [['MNE nodepth', 'MNE', 0, 1/9], ['MNE depth', 'MNE', 0.8, 1/9], ['dSPM', 'dSPM', 0.8, 1/9], ['sLORETA', 'sLORETA', 0.8, 1/9], ['sLORETA nodepth', 'sLORETA', 0, 1/9], ['eLORETA', 'eLORETA', 0.8, 1/9], ['sLORETA l2=1', 'sLORETA', 0.8, 1], ['eLORETA l2=1', 'eLORETA', 0.8, 1], ['dSPM nodepth', 'dSPM', 0, 1/9]] as const) {
      const t0 = Date.now();
      const inv = makeMinNorm(gain, C, method, { depth, lambda2: l2 });
      const t1_ = Date.now();
      const r = resolutionMetrics(inv, gain, pos, all, 'psf');
      const med = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
      const grp = (g: number) => all.filter((j) => (g === 0 ? gn[j] < t1 : g === 1 ? gn[j] >= t1 && gn[j] < t2 : gn[j] >= t2));
      const ple = Array.from(r.ple), sd = Array.from(r.sd);
      const zero = ple.filter((v) => v < 1e-9).length / n;
      console.log(mont, name.padEnd(16), 'medPLE', (med(ple) * 1000).toFixed(1), 'mm; zero', (zero * 100).toFixed(1), '%; medPLE weak/mid/strong', [0, 1, 2].map((g) => (med(grp(g).map((j) => ple[j])) * 1000).toFixed(1)).join('/'), 'medSD', (med(sd) * 1000).toFixed(1), 'ms', t1_ - t0, Date.now() - t1_);
    }
  }
});
