import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, pickSources } from '../../data/sourceModel';
import { decodeNoiseCov, meanSingleTrialCov } from '../../data/erpcoreSource';
import { makeMinNorm, resolutionMetrics } from '../inverse';
import { adHocCov } from '../../../components/demos/source/mnShared';
const root = resolve(__dirname, '../../../..');
const buf = (n: string) => { const b = readFileSync(resolve(root, 'public/data', n)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const js = (n: string) => JSON.parse(readFileSync(resolve(root, 'public/data', n), 'utf8'));
const med = (a: number[]) => { const s = a.slice().sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
it('e13', () => {
  const mesh = decodeMesh(js('src_mesh.json'), buf('src_mesh.bin'));
  const nc = decodeNoiseCov(js('erpcore_n170_noisecov.json'), buf('erpcore_n170_noisecov.bin'));
  const lf = pickMontage(decodeLeadfield(js('src_lf_fixed.json'), buf('src_lf_fixed.bin')), nc.meta.channels);
  for (const set of ['ico3'] as const) {
    const idx = set === 'ico3' ? Array.from(mesh.ico3) : null;
    const sub = idx ? pickSources(lf, idx) : lf; const n = sub.nSrc;
    const ids = idx ?? Array.from({ length: n }, (_, i) => i);
    const pos = new Float64Array(3 * n); ids.forEach((v, k) => { for (let d = 0; d < 3; d++) pos[3 * k + d] = mesh.pos[3 * v + d]; });
    const g = { G: sub.G, nChan: sub.nChan, nSrc: n };
    const probe = set === 'all' ? Array.from({ length: n }, (_, i) => i).filter((i) => i % 4 === 0) : Array.from({ length: n }, (_, i) => i);
    for (const [cn, C] of [['adhoc', adHocCov(28)], ['real', meanSingleTrialCov(nc)]] as const) for (const m of ['MNE', 'dSPM', 'sLORETA'] as const) {
      const inv = makeMinNorm(g, C, m, { lambda2: 1 / 9, depth: 0.8 });
      const r = resolutionMetrics(inv, g, pos, probe, 'psf');
      let mw = 0; let pk = 0; for (const j of probe) { let b = 0, bi = 0; for (let i = 0; i < n; i++) { let v = 0; for (let c = 0; c < g.nChan; c++) v += inv.K[i * g.nChan + c] * g.G[c * n + j]; if (Math.abs(v) > b) { b = Math.abs(v); bi = i; } } if (mesh.label[ids[bi]] < 0) mw++; pk++; } console.log('MW', cn, m, (100 * mw / pk).toFixed(1));
      console.log('S', set, cn, m, 'medPLE', med(Array.from(r.ple)).toFixed(4), 'medSD', med(Array.from(r.sd)).toFixed(4));
    }
  }
});
