import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, pickSources, vertexPlace, vertexDistance } from '../../data/sourceModel';
import { labelCentre } from '../../../components/demos/source/bfShared';
import { makeTruth, simulate } from '../../../components/demos/source/sbSim';
import { backgroundNoiseCov } from '../beamformer';
import { makeMinNorm } from '../inverse';
import { gammaMap, mxne } from '../sparse';
const root = resolve(__dirname, '../../../..');
const rd = (p: string) => { const b = readFileSync(resolve(root, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
it('sbtune', () => {
  const lf0 = decodeLeadfield(JSON.parse(readFileSync(resolve(root, 'public/data/src_lf_fixed.json'), 'utf8')), rd('public/data/src_lf_fixed.bin'));
  const mesh = decodeMesh(JSON.parse(readFileSync(resolve(root, 'public/data/src_mesh.json'), 'utf8')), rd('public/data/src_mesh.bin'));
  for (const mont of ['64'] as const) {
    const lf = pickSources(pickMontage(lf0, mont), mesh.ico3);
    const gain = { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc };
    const N = backgroundNoiseCov(gain);
    const seeds: [number, number] = [labelCentre(mesh, 'superiortemporal', 'lh'), labelCentre(mesh, 'inferiorparietal', 'rh')];
    for (const sc of ['two', 'patch'] as const) for (const snr of [1, 3]) {
      const truth = makeTruth(mesh, sc, seeds);
      const { data } = simulate(gain, truth, N, snr);
      const d4 = (k: number) => mesh.ico3[k];
      const dist = (act: number[]) => truth.centres.map((c) => act.length ? Math.min(...act.map((a) => vertexDistance(mesh, d4(a), d4(c)))) * 100 : NaN);
      console.log(mont, sc, snr, 'truth n', truth.sources.length, truth.centres.map((c) => vertexPlace(mesh, d4(c))).join(' / '));
      for (const alpha of [30, 50, 70]) {
        const t0 = performance.now(); const r = mxne(gain, N, data, { alpha });
        console.log('  mxne', alpha, (performance.now() - t0).toFixed(0) + 'ms', 'n', r.active.length, 'ev', r.explained.toFixed(3), 'dist', dist(r.active).map((x) => x.toFixed(1)).join(','));
      }
      for (const a of [0.5, 1, 2]) {
        const t0 = performance.now(); const r = gammaMap(gain, N, data, { alpha: a, maxIter: 2000 });
        const act = r.active.filter((_, k) => r.rms[r.active[k]] > 1e-3 * Math.max(...r.rms));
        console.log('  gmap', a, (performance.now() - t0).toFixed(0) + 'ms', r.iterations, 'n', act.length, 'ev', r.explained.toFixed(3), 'dist', dist(act).map((x) => x.toFixed(1)).join(','));
      }
      const inv = makeMinNorm(gain, N, 'dSPM');
      const st = inv.applyTimes(data); const rms = st.map((r) => Math.sqrt(r.reduce((s, x) => s + x * x, 0) / r.length));
      let k = 0; rms.forEach((x, j) => { if (x > rms[k]) k = j; });
      console.log('  dspm peak', vertexPlace(mesh, d4(k)), dist([k]).map((x) => x.toFixed(1)).join(','));
    }
  }
}, 300000);
