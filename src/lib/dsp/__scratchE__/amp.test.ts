import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, pickSources, vertexDistance } from '../../data/sourceModel';
import { labelCentre } from '../../../components/demos/source/bfShared';
import { makeTruth, simulate } from '../../../components/demos/source/sbSim';
import { backgroundNoiseCov } from '../beamformer';
import { gammaMap, mxne } from '../sparse';
const root = resolve(__dirname, '../../../..');
const rd = (p: string) => { const b = readFileSync(resolve(root, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
it('amp', () => {
  const L: string[] = [];
  const lf0 = decodeLeadfield(JSON.parse(readFileSync(resolve(root, 'public/data/src_lf_fixed.json'), 'utf8')), rd('public/data/src_lf_fixed.bin'));
  const mesh = decodeMesh(JSON.parse(readFileSync(resolve(root, 'public/data/src_mesh.json'), 'utf8')), rd('public/data/src_mesh.bin'));
  const l3 = pickSources(pickMontage(lf0, '64'), mesh.ico3); const g3 = { G: l3.G, nChan: l3.nChan, nSrc: l3.nSrc };
  const N3 = backgroundNoiseCov(g3);
  const seeds: [number, number] = [labelCentre(mesh, 'superiortemporal', 'lh'), labelCentre(mesh, 'inferiorparietal', 'rh')];
  const pk = (a: ArrayLike<number>) => Math.max(...Array.from(a, Math.abs));
  for (const sc of ['two', 'patch'] as const) {
    const truth = makeTruth(mesh, sc, seeds);
    const sim = simulate(g3, truth, N3, 2);
    L.push(`${sc} scale ${sim.scale} dist sources ${sc === 'two' ? (100 * vertexDistance(mesh, mesh.ico3[truth.centres[0]], mesh.ico3[truth.centres[1]])).toFixed(1) : ''}`);
    const trueTc = sc === 'patch' ? [truth.sources.reduce((acc, s) => acc.map((v, t) => v + s.tc[t] * sim.scale), new Float64Array(truth.sources[0].tc.length))] : truth.sources.map((s) => s.tc.map((v) => v * sim.scale));
    L.push('patch members ' + truth.sources.map((s) => s.idx).join(','));
    const runs: [string, any][] = [['mxne50', mxne(g3, N3, sim.data, { alpha: 50 })], ['mxne50nodebias', mxne(g3, N3, sim.data, { alpha: 50, debias: false })], ['mxne30', mxne(g3, N3, sim.data, { alpha: 30 })], ['gamma2', gammaMap(g3, N3, sim.data, { alpha: 2, maxIter: 600 })]];
    for (const [name, r] of runs) {
      const parts = truth.centres.map((c, i) => {
        let best = -1, bd = 1e9; r.active.forEach((q: number, k: number) => { const d = vertexDistance(mesh, mesh.ico3[q], mesh.ico3[c]); if (d < bd) { bd = d; best = k; } });
        const sumAll = sc === 'patch' ? r.X.reduce((acc: Float64Array, x: Float64Array) => acc.map((v, t) => v + x[t]), new Float64Array(r.X[0].length)) : null;
        return `c${i}: true pk ${pk(trueTc[i]).toFixed(1)} est pk ${pk(r.X[best]).toFixed(1)}${sumAll ? ` sumActive pk ${pk(sumAll).toFixed(1)}` : ''}`;
      });
      L.push(`  ${name}: n ${r.active.length} ${parts.join(' | ')} actives ${r.active.map((q: number) => `${q}:${pk(r.X[r.active.indexOf(q)]).toFixed(1)}`).join(' ')}`);
    }
  }
  writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/src/E/amp.txt', L.join('\n') + '\n');
}, 600000);
