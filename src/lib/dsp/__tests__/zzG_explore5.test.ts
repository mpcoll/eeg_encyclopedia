import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeMesh, decodeLeadfield, pickMontage, vertexDistance } from '../../data/sourceModel';
import { makeMinNorm } from '../inverse';
import { envelopeCorrelation } from '../sourceAnalysis';
import { identityCov } from '../../../components/demos/source/saShared';
import { connSites, simulateConn, projectComplex, CONN_DEFAULT } from '../../../components/demos/source/scConn';

const root = resolve(__dirname, '../../../..');
const rd = (p: string) => { const b = readFileSync(resolve(root, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const mesh = decodeMesh(JSON.parse(readFileSync(resolve(root, 'public/data/src_mesh.json'), 'utf8')), rd('public/data/src_mesh.bin'));
const lfAll = decodeLeadfield(JSON.parse(readFileSync(resolve(root, 'public/data/src_lf_fixed.json'), 'utf8')), rd('public/data/src_lf_fixed.bin'));
const lname = (v: number) => `${mesh.labelNames[mesh.label[v]] ?? 'none'}-${mesh.hemi[v] ? 'rh' : 'lh'}`;

it('explore5', () => {
  const lf = pickMontage(lfAll, '64');
  const S0 = connSites(mesh);
  const op = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, identityCov(64), 'MNE');
  for (const sharedEnv of [0.5, 0.8]) {
    const sim = simulateConn(lf, S0, { ...CONN_DEFAULT, ampA: 40, ampB: 40 }, { nTimes: 6000, seed: 2, envelopeOnly: true, sharedEnv });
    // subsample every 4th
    const sub = sim.sensors.map((s) => ({ re: s.re.filter((_, t) => t % 6 === 0), im: s.im.filter((_, t) => t % 6 === 0) }));
    const t0 = Date.now();
    const ico3 = Array.from(mesh.ico3);
    const [seed] = projectComplex(op.K, 64, [S0.A], sub);
    const plain = new Float64Array(ico3.length), orth = new Float64Array(ico3.length);
    ico3.forEach((v, k) => { const [z] = projectComplex(op.K, 64, [v], sub); plain[k] = envelopeCorrelation(seed, z, { log: true }); orth[k] = envelopeCorrelation(seed, z, { log: true, orthogonalize: true }); });
    console.log('shared', sharedEnv, 'ms', Date.now() - t0, 'true env corr A-B', envelopeCorrelation(sim.zA, sim.zB, { log: true }).toFixed(2));
    const bins = [0, 2, 4, 6, 8, 10, 12, 16]; 
    for (let b = 0; b < bins.length - 1; b++) {
      const sel = ico3.map((v, k) => [vertexDistance(mesh, S0.A, v) * 100, k] as const).filter(([d]) => d >= bins[b] && d < bins[b + 1]).map(([, k]) => k);
      console.log(`  ${bins[b]}-${bins[b+1]} cm n=${sel.length} plain ${(sel.reduce((a, k) => a + plain[k], 0) / sel.length).toFixed(3)} orth ${(sel.reduce((a, k) => a + orth[k], 0) / sel.length).toFixed(3)}`);
    }
    const kB = ico3.reduce((best, v, k) => vertexDistance(mesh, v, S0.B) < vertexDistance(mesh, ico3[best], S0.B) ? k : best, 0);
    let bo = 0; orth.forEach((v, k) => { if (vertexDistance(mesh, ico3[k], S0.A) > 0.03 && v > orth[bo]) bo = k; });
    console.log('  at B plain', plain[kB].toFixed(3), 'orth', orth[kB].toFixed(3), 'orth peak (>3cm from seed)', lname(ico3[bo]), orth[bo].toFixed(3), (vertexDistance(mesh, ico3[bo], S0.B) * 100).toFixed(1), 'cm from B');
  }
});
