import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, vertexNeighbors } from '../../data/sourceModel';
import { decodeAverages } from '../../data/erpcore';
import { makeLcmv, makeMinNorm } from '../inverse';
import { mxne } from '../sparse';
import * as IC from '../inverseCompare';
const root = resolve(__dirname, '../../../..');
function pair(name: string) {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const b = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}
it('numbers', () => {
  const mesh = decodeMesh(...pair('src_mesh'));
  const lf0 = decodeLeadfield(...pair('src_lf_fixed'));
  const all = pickMontage(lf0, 'all');
  const ex = IC.exampleVertices(mesh, all);
  console.log('EX', JSON.stringify(ex));
  const mk = (mont: any) => { const lf = pickMontage(lf0, mont); return { lf, gain: { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, Cn: IC.brainNoiseCov(lf) }; };
  const m64 = mk('64');
  const inv = (m: any, method: string) => {
    if (method === 'LCMV') { const Cd = IC.brainNoiseCov(m.lf, 1); for (let k = 0; k < Cd.length; k++) Cd[k] += m.Cn[k]; return makeLcmv(m.gain, Cd, m.Cn); }
    if (method.endsWith('0')) return makeMinNorm(m.gain, m.Cn, method.slice(0, -1) as any, { depth: null });
    return makeMinNorm(m.gain, m.Cn, method as any);
  };
  for (const method of ['dSPM', 'sLORETA', 'LCMV', 'MNE0']) {
    const K = inv(m64, method);
    for (const v of [ex.central, ex.insula]) {
      const p = IC.functionMetrics(IC.resolutionFunction(K, m64.gain, v, 'psf'), v, mesh.pos);
      const c = IC.functionMetrics(IC.resolutionFunction(K, m64.gain, v, 'ctf'), v, mesh.pos);
      console.log('PSFCTF', method, v, 'PSF', (1000*p.ple).toFixed(1), (1000*p.sd).toFixed(1), p.relAmp.toFixed(3), 'CTF', (1000*c.ple).toFixed(1), (1000*c.sd).toFixed(1), c.relAmp.toFixed(3));
    }
  }
  for (const [mont, method, kind] of [['64', 'dSPM', 'psf'], ['19', 'MNE', 'ctf'], ['64', 'LCMV', 'psf']] as const) {
    const m = mk(mont);
    const r = IC.resolutionMaps(inv(m, method), m.gain, mesh.pos, mesh.ico3, kind);
    const z = Array.from(r.ple).filter((x) => x * 1000 < 0.5).length / r.ple.length;
    console.log('MAPS', mont, method, kind, 'ple', (1000*IC.quantile(r.ple, .5)).toFixed(2), (1000*IC.quantile(r.ple, .9)).toFixed(2), 'sd', (1000*IC.quantile(r.sd, .5)).toFixed(2), (1000*IC.quantile(r.sd, .9)).toFixed(2), 'oa', IC.quantile(r.oa, .5).toFixed(3), IC.quantile(r.oa, .9).toFixed(3), 'zero', (100*z).toFixed(0));
  }
  for (const v of ['occipital', 'central', 'insula'] as const) for (const method of ['MNE0', 'dSPM0', 'sLORETA0']) {
    const K = inv(m64, method);
    const f = IC.resolutionFunction(K, m64.gain, ex[v], 'psf');
    const g = IC.resolutionFunction(K, m64.gain, ex.occipital, 'psf');
    const a = IC.functionMetrics(f, ex[v], mesh.pos); const b = IC.functionMetrics(g, ex.occipital, mesh.pos);
    console.log('HAUK', v, method, (1000*a.ple).toFixed(0), (1000*a.sd).toFixed(0), (a.oa / b.oa).toFixed(3));
  }
  const scs = IC.makeScenarios(mesh, all); scs.correlated.rho = 0.98;
  const areas = IC.vertexAreas(mesh); const nb = vertexNeighbors(mesh);
  const mn = { MNE: inv(m64, 'MNE'), dSPM: inv(m64, 'dSPM'), sLORETA: inv(m64, 'sLORETA'), eLORETA: inv(m64, 'eLORETA') } as any;
  for (const [sid, snr, data] of [['correlated', 3, 'exact'], ['correlated', 3, 'recording'], ['deep', 10, 'exact'], ['extended', 3, 'exact'], ['close', 1, 'recording'], ['focal', 3, 'exact'], ['two', 3, 'exact'], ['close', 3, 'exact']] as const) {
    const res = IC.runArena(m64.lf, m64.Cn, mn, scs[sid], snr, data, 1, mesh, areas, nb, (g, Cd, Cn) => makeLcmv(g, Cd, Cn), (g, Cn, d) => mxne(g, Cn, d, { alpha: 50 }));
    console.log('ARENA', sid, snr, data, JSON.stringify(scs[sid].sources.map(v => v.length > 3 ? v.length : v)), res.map((r) => `${r.method} ${(1000*r.score.peakError).toFixed(0)} ${r.score.found.filter(Boolean).length} ${(1e4*r.score.areaHalfMax).toFixed(1)} ${(100*r.score.areaNearTruth).toFixed(0)}`).join(' | '));
  }
  console.log('EXTENDED', JSON.stringify(scs.extended.sources[0]));
  // N170
  const metaN = JSON.parse(readFileSync(resolve(root, 'public/data/erpcore_n170.json'), 'utf8'));
  const bN = readFileSync(resolve(root, 'public/data/erpcore_n170.bin'));
  const avg = decodeAverages(metaN, new Int16Array(bN.buffer.slice(bN.byteOffset, bN.byteOffset + bN.byteLength)));
  const lfE = pickMontage(lf0, avg.meta.channels); const gE = { G: lfE.G, nChan: lfE.nChan, nSrc: lfE.nSrc };
  const diff = avg.data[0].map((subj, s) => subj.map((x, c) => x.map((v, t) => v - avg.data[1][s][c][t])));
  const inp = IC.erpInverseInputs(diff, avg.times, [110, 150], [-200, 0], [0, 500]);
  console.log('N170 nwin', inp.xs[0].length, 'x PO8', inp.x[avg.meta.channels.indexOf('PO8')].toFixed(3));
  const ests: Record<string, Float64Array> = {};
  for (const m of ['MNE', 'dSPM', 'sLORETA', 'eLORETA'] as const) ests[m] = makeMinNorm(gE, inp.noiseCov, m).apply(inp.x).map(Math.abs);
  ests.LCMV = makeLcmv(gE, inp.dataCov, inp.noiseCov).apply(inp.x).map(Math.abs);
  const mx = mxne(gE, inp.noiseCov, inp.xs, { alpha: 50 });
  for (const [k, e] of Object.entries(ests)) { let pk = 0; for (let i = 0; i < e.length; i++) if (e[i] > e[pk]) pk = i; console.log('N170', k, pk, mesh.labelNames[mesh.label[pk]] ?? 'medial', mesh.hemi[pk], Object.values(ests).map((o) => IC.absCorrelation(e, o).toFixed(2)).join(' ')); }
  console.log('N170 MxNE', mx.active.join(','), mx.active.map((i) => (mesh.labelNames[mesh.label[i]] ?? 'medial') + mesh.hemi[i]).join(','));
}, 900000);
