import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeGm } from '../../data/gmEegbci';
import * as g from '../graph';
import { rng } from '../random';
import { tTestRel } from '../stats';

const root = resolve(__dirname, '../../../..');
const meta = JSON.parse(readFileSync(resolve(root, 'public/data/gm_eegbci_alpha.json'), 'utf8'));
const b = readFileSync(resolve(root, 'public/data/gm_eegbci_alpha.bin'));
const D = decodeGm(meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
const n = D.n;
const f = (v: number) => v.toFixed(3);

it('threshold demo numbers', () => {
  for (const [cond, m, mode, v] of [['closed', 'coh', 'density', 0.1], ['closed', 'wpli', 'density', 0.1], ['open', 'coh', 'density', 0.1], ['closed', 'coh', 'mst', 0], ['closed', 'coh', 'absolute', 0.5], ['open', 'coh', 'absolute', 0.5], ['closed', 'coh', 'density', 0.3], ['closed','coh','density',0.04]] as const) {
    const W = D.mean[cond][m];
    const A = mode === 'density' ? g.thresholdDensity(W, n, v) : mode === 'absolute' ? g.thresholdAbsolute(W, n, v) : g.maximumSpanningTree(W, n);
    const ps = g.pathStats(A, n);
    const deg = g.degrees(A, n);
    let hub = 0; for (let i = 1; i < n; i++) if (deg[i] > deg[hub]) hub = i;
    const sw = g.smallWorld(A, n, rng(1), 10);
    const com = g.louvain(A, n);
    let wmin = Infinity; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (A[i * n + j]) wmin = Math.min(wmin, W[i * n + j]);
    // mean edge length in topomap units
    const p = D.meta.pos2d; let len = 0, mm = 0;
    const ch = D.meta.channels; const ref = ['Fpz','Oz','T7','T8'].map(c => ch.findIndex(x => x.toLowerCase() === c.toLowerCase()));
    let cx = 0, cy = 0; for (const i of ref) { cx += p[i][0] / 4; cy += p[i][1] / 4; }
    let r0 = 0; for (const i of ref) r0 += Math.hypot(p[i][0]-cx, p[i][1]-cy) / 4;
    const Ls: number[] = [];
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (A[i * n + j]) { const l = Math.hypot(p[i][0]-p[j][0], p[i][1]-p[j][1]); Ls.push(l / (2 * r0)); len += l; mm++; }
    console.log('LEN', cond, m, mode, v, 'mean frac', (Ls.reduce((a,b)=>a+b,0)/Ls.length).toFixed(3), 'frac<0.2', (Ls.filter(x=>x<0.2).length/Ls.length).toFixed(2), 'frac>0.5', (Ls.filter(x=>x>0.5).length/Ls.length).toFixed(2));
    console.log(cond, m, mode, v, 'edges', g.nEdges(A, n), 'wmin', f(wmin), 'C', f(g.averageClustering(A, n)), 'L', f(ps.charPath), 'E', f(ps.efficiency), 'giant', ps.giant, 'hub', D.meta.channels[hub], deg[hub], 'gamma', f(sw.gamma), 'lambda', f(sw.lambda), 'sigma', f(sw.sigma), 'ncomm', new Set(Array.from(com)).size, 'Q', f(g.modularity(A, n, com)), 'meanlen cm', (100*len/mm).toFixed(1));
  }
});

it('density demo numbers', () => {
  for (const [m, mode, v] of [['coh', 'absolute', 0.5], ['coh', 'density', 0.15], ['wpli', 'absolute', 0.5], ['wpli', 'density', 0.15], ['coh','absolute',0.4]] as const) {
    const res: Record<string, { d: number[]; C: number[]; E: number[] }> = {};
    for (const c of ['open', 'closed'] as const) {
      res[c] = { d: [], C: [], E: [] };
      for (const W of D.matrices[c][m]) {
        const A = mode === 'density' ? g.thresholdDensity(W, n, v) : g.thresholdAbsolute(W, n, v);
        res[c].d.push(g.density(A, n)); res[c].C.push(g.averageClustering(A, n)); res[c].E.push(g.pathStats(A, n).efficiency);
      }
    }
    const mean = (x: number[]) => x.reduce((s, y) => s + y, 0) / x.length;
    const out = (['d', 'C', 'E'] as const).map((k) => { const t = tTestRel(res.closed[k], res.open[k]); return `${k}: open ${f(mean(res.open[k]))} closed ${f(mean(res.closed[k]))} t ${t.t.toFixed(2)} p ${t.p.toExponential(2)}`; });
    console.log(m, mode, v, out.join(' | '));
  }
  // mean weight per condition
  for (const m of ['coh','wpli'] as const) for (const c of ['open','closed'] as const) { const W = D.mean[c][m]; let s=0; for (let i=0;i<n;i++) for (let j=i+1;j<n;j++) s+=W[i*n+j]; console.log('mean weight', m, c, f(s/g.nPairs(n))); }
  // random graph clustering at densities
  const r = rng(5);
  for (const d of [0.1, 0.15, 0.3]) { let s = 0; for (let k = 0; k < 20; k++) s += g.averageClustering(g.randomGraph(n, Math.round(d * g.nPairs(n)), r), n); console.log('random C at', d, f(s / 20)); }
});

it('WS numbers (1 realization)', () => {
  const N = 1000, K = 10;
  const L = g.ringLattice(N, K); const C0 = g.averageClustering(L, N); const L0 = g.pathStats(L, N).charPath;
  console.log('C0', f(C0), 'L0', f(L0));
  for (const p of [0.001, 0.01, 0.1, 1]) { const A = g.wattsStrogatz(N, K, p, rng(3)); console.log('p', p, 'C', f(g.averageClustering(A, N) / C0), 'L', f(g.pathStats(A, N).charPath / L0)); }
}, 120000);
