import { it } from 'vitest';
import { readFileSync } from 'node:fs';
import { decodeMesh, decodeLeadfield, pickMontage, nearestVertex, simulateScalp, vertexDistance } from '../../data/sourceModel';
import { makeMinNorm } from '../inverse';
const load = (n: string) => { const b = readFileSync(`public/data/${n}.bin`); return [JSON.parse(readFileSync(`public/data/${n}.json`, 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const; };
it('probe', () => {
  const [mm, mb] = load('src_mesh'); const mesh = decodeMesh(mm, mb);
  const [lm, lb] = load('src_lf_fixed'); const lf = decodeLeadfield(lm, lb);
  console.log(mesh.nVertices, lf.nChan, lf.nSrc, Object.keys(mesh.montages));
  const A = nearestVertex(mesh, [-0.055, -0.020, 0.005]); const B = nearestVertex(mesh, [0.055, -0.020, 0.005]); const C = nearestVertex(mesh, [-0.045, -0.050, 0.035]);
  console.log('A', A, mesh.labelNames[mesh.label[A]], 'B', B, mesh.labelNames[mesh.label[B]], 'C', C, mesh.labelNames[mesh.label[C]], 'dAC', vertexDistance(mesh, A, C));
  for (const mont of ['19','32','64','all'] as const) {
    const g = pickMontage(lf, mont, { mesh });
    const col = (j: number) => Float64Array.from({length: g.nChan}, (_, c) => g.G[c*g.nSrc + j]);
    const corr = (a: Float64Array, b: Float64Array) => { let ab=0,aa=0,bb=0; for (let i=0;i<a.length;i++){ab+=a[i]*b[i];aa+=a[i]*a[i];bb+=b[i]*b[i];} return ab/Math.sqrt(aa*bb); };
    const t0 = performance.now();
    const T = 200; const sf = 250;
    const ta = Float64Array.from({length:T},(_,t)=>{const s=t/sf-0.1; return 10*Math.exp(-0.5*((s-0.1)/0.015)**2);});
    const tb = Float64Array.from({length:T},(_,t)=>{const s=t/sf-0.1; return 10*Math.exp(-0.5*((s-0.13)/0.015)**2);});
    const sim = simulateScalp(g, [{index:A, amplitude: ta},{index:B, amplitude: tb}], {snr: 5, seed: 1});
    // noise variance
    let pn=0; for (const r of sim.noise) for (const v of r) pn+=v*v; const s2 = pn/(g.nChan*T);
    const C0 = new Float64Array(g.nChan*g.nChan); for (let i=0;i<g.nChan;i++) C0[i*g.nChan+i]=s2;
    const inv = makeMinNorm({G: g.G, nChan: g.nChan, nSrc: g.nSrc}, C0, 'dSPM');
    const est = inv.applyTimes(sim.data);
    const t1 = performance.now();
    console.log(mont, 'topo r AB', corr(col(A), col(B)).toFixed(3), 'AC', corr(col(A), col(C)).toFixed(3), 'estA~A', corr(est[A], ta).toFixed(3), 'estA~B', corr(est[A], tb).toFixed(3), 'estB~B', corr(est[B], tb).toFixed(3), 'ms', (t1-t0).toFixed(0));
  }
});
