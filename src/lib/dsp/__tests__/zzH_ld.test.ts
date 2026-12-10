import { readFileSync, appendFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, type MontageName } from '../../data/sourceModel';
import { montageInverse, montageResolution, summarize, labelsCovered, labelTitle, lobeOfVertex } from '../lowDensity';
import { gaussian, rng } from '../random';
const log = (...a: unknown[]) => appendFileSync('/tmp/claude-0/s/893837794733/scratchpad/src/H/ld.txt', a.join(' ') + '\n');
const root = resolve(__dirname, '../../../..');
function pair(name: string) {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const b = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}
it('ld', async () => {
  const mesh = decodeMesh(...pair('src_mesh'));
  const all = decodeLeadfield(...pair('src_lf_fixed'));
  const M: MontageName[] = ['19', 'erpcore', '32', '64', 'all'];
  for (const method of ['sLORETA', 'dSPM', 'MNE'] as const)
    for (const snr of [null, 10, 3, 1]) {
      for (const m of M) {
        const lf = pickMontage(all, m);
        const { inv } = montageInverse(lf, method);
        const r = (await montageResolution(mesh, lf, inv, mesh.ico3, { snr, seed: 1, chunk: 5000 }))!;
        const s = summarize(mesh, mesh.ico3, r);
        // ventral vs lateral: mean ple for sources with z < -10 mm vs others
        let a = 0, na = 0, b = 0, nb = 0;
        for (let k = 0; k < mesh.ico3.length; k++) { const j = mesh.ico3[k]; if (mesh.pos[3*j+2] < -0.01) { a += r.ple[k]; na++; } else { b += r.ple[k]; nb++; } }
        log(method, snr, m, lf.nChan, 'PLE', (s.medianPle*1e3).toFixed(1), 'SD', (s.medianSd*1e3).toFixed(1), 'label', s.pctLabel.toFixed(0), 'lobe', s.pctLobe.toFixed(0), 'hemi', s.pctHemi.toFixed(0), 'inferior/other mean PLE', (1e3*a/na).toFixed(1), (1e3*b/nb).toFixed(1), na);
      }
    }
}, 600000);
it('claims', async () => {
  const mesh = decodeMesh(...pair('src_mesh'));
  const all = decodeLeadfield(...pair('src_lf_fixed'));
  for (const m of ['19', 'all'] as MontageName[]) {
    const lf = pickMontage(all, m); const { inv } = montageInverse(lf, 'sLORETA');
    const j = 531; const n = lf.nChan; const x = new Float64Array(n); let ss = 0;
    for (let c = 0; c < n; c++) { x[c] = 10 * lf.G[c * lf.nSrc + j]; ss += x[c] * x[c]; }
    const g = gaussian(rng(1)); const e = Float64Array.from({ length: n }, () => g()); const mean = e.reduce((p, q) => p + q, 0) / n;
    const sigma = Math.sqrt(ss / n) / 3; for (let c = 0; c < n; c++) x[c] += sigma * (e[c] - mean);
    const est = inv.apply(x); let p = 0; for (let i = 0; i < est.length; i++) if (Math.abs(est[i]) > Math.abs(est[p])) p = i;
    const pos = mesh.pos; const err = Math.hypot(pos[3*p]-pos[3*j], pos[3*p+1]-pos[3*j+1], pos[3*p+2]-pos[3*j+2]);
    log('claims', m, 'true', mesh.labelNames[mesh.label[j]], 'peak', mesh.labelNames[mesh.label[p]], lobeOfVertex(mesh, p), (err*1e3).toFixed(1), JSON.stringify(labelsCovered(mesh, est).slice(0, 5).map(c => [c.hemi, labelTitle(c.name), Math.round(c.share*100)])));
  }
}, 60000);
