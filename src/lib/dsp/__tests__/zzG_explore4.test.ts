import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeMesh, decodeLeadfield, pickMontage, vertexDistance } from '../../data/sourceModel';
import { makeMinNorm } from '../inverse';
import { sourcePower, seedCoherency, coherency, wpli, envelopeCorrelation } from '../sourceAnalysis';
import { identityCov } from '../../../components/demos/source/saShared';
import { connSites, exactCsd, simulateConn, projectComplex, CONN_DEFAULT } from '../../../components/demos/source/scConn';

const root = resolve(__dirname, '../../../..');
const rd = (p: string) => { const b = readFileSync(resolve(root, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const mesh = decodeMesh(JSON.parse(readFileSync(resolve(root, 'public/data/src_mesh.json'), 'utf8')), rd('public/data/src_mesh.bin'));
const lfAll = decodeLeadfield(JSON.parse(readFileSync(resolve(root, 'public/data/src_lf_fixed.json'), 'utf8')), rd('public/data/src_lf_fixed.bin'));
const lname = (v: number) => `${mesh.labelNames[mesh.label[v]] ?? 'none'}-${mesh.hemi[v] ? 'rh' : 'lh'}`;

it('explore4', () => {
  const lf = pickMontage(lfAll, '64');
  const S0 = connSites(mesh);
  console.log('sites', lname(S0.A), lname(S0.B), lname(S0.C), 'An', lname(S0.An), (vertexDistance(mesh, S0.A, S0.An) * 100).toFixed(1), 'Bn', lname(S0.Bn), 'AB', (vertexDistance(mesh, S0.A, S0.B)*100).toFixed(1), 'sulc', mesh.sulc[S0.A].toFixed(1), mesh.sulc[S0.B].toFixed(1));
  for (const meth of ['MNE', 'eLORETA'] as const) {
    const op = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, identityCov(64), meth);
    for (const lag of [90, 0]) {
      const S = exactCsd(lf, S0, { ...CONN_DEFAULT, lagDeg: lag });
      const P = sourcePower(op.K, op.nSrc, op.nChan, S);
      for (const seed of [S0.A, S0.An]) {
        const C = seedCoherency(op.K, op.nSrc, op.nChan, S, seed, P);
        const abs = (v: number) => Math.hypot(C.re[v], C.im[v]);
        // peak of |imcoh| location
        let bi = 0; for (let v = 0; v < op.nSrc; v++) if (Math.abs(C.im[v]) > Math.abs(C.im[bi])) bi = v;
        // fraction of vertices with |coh| > 0.5
        let n5 = 0; for (let v = 0; v < op.nSrc; v++) if (abs(v) > 0.5) n5++;
        console.log(meth, 'lag', lag, 'seed', seed === S0.A ? 'A' : 'An', '|coh| An', abs(S0.An).toFixed(2), 'B', abs(S0.B).toFixed(2), 'Bn', abs(S0.Bn).toFixed(2), 'C', abs(S0.C).toFixed(2), 'imc B', C.im[S0.B].toFixed(3), 'Bn', C.im[S0.Bn].toFixed(3), 'An', C.im[S0.An].toFixed(3), 'peak im', lname(bi), (vertexDistance(mesh, bi, S0.B)*100).toFixed(1), 'cm from B; n|coh|>.5', n5);
      }
    }
  }
  // time domain
  const op = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, identityCov(64), 'MNE');
  for (const lag of [90, 30, 0]) for (const T of [6000]) {
    const t0 = Date.now();
    const sim = simulateConn(lf, S0, { ...CONN_DEFAULT, lagDeg: lag }, { nTimes: T, seed: 1 });
    const [a, an, b, bn, c] = projectComplex(op.K, 64, [S0.A, S0.An, S0.B, S0.Bn, S0.C], sim.sensors);
    const row = (x: any, y: any) => { const co = coherency(x, y); return `coh ${Math.hypot(co.re, co.im).toFixed(2)} im ${co.im.toFixed(2)} wpli ${wpli(x, y).toFixed(2)} aec ${envelopeCorrelation(x, y).toFixed(2)} orth ${envelopeCorrelation(x, y, { orthogonalize: true }).toFixed(2)}`; };
    console.log('lag', lag, 'T', T, 'ms', Date.now() - t0);
    console.log('  A-B ', row(a, b)); console.log('  A-An', row(a, an)); console.log('  A-C ', row(a, c)); console.log('  An-Bn', row(an, bn));
  }
});
