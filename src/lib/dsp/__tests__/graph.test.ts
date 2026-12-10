import { describe, expect, it } from 'vitest';
import fixture from './fixtures/graph_networkx.json';
import {
  averageClustering,
  clustering,
  degrees,
  louvain,
  maximumSpanningTree,
  modularity,
  nEdges,
  pairsToMatrix,
  pathStats,
  randomGraph,
  rewireDegreePreserving,
  ringLattice,
  smallWorld,
  thresholdDensity,
  transitivity,
  wattsStrogatz,
  weightedClustering,
} from '../graph';
import { rng } from '../random';

interface Case {
  n: number;
  density: number;
  pairs: number[];
  edges: number[][];
  mst: number[][];
  degrees: number[];
  clustering: number[];
  avg_clustering: number;
  transitivity: number;
  weighted_clustering: number[];
  char_path: number;
  global_efficiency: number;
  connected_fraction: number;
  giant: number;
  partition: number[];
  modularity_partition: number;
  louvain_q_networkx: number;
}

const cases = (fixture as { cases: Case[] }).cases;

describe('graph metrics vs networkx', () => {
  for (const c of cases) {
    it(`n = ${c.n}, density ${c.density}`, () => {
      const W = pairsToMatrix(c.pairs, c.n);
      const A = thresholdDensity(W, c.n, c.density);
      expect(nEdges(A, c.n)).toBe(c.edges.length);
      for (const [i, j] of c.edges) expect(A[i * c.n + j]).toBe(1);
      expect(Array.from(degrees(A, c.n))).toEqual(c.degrees);
      const cl = clustering(A, c.n);
      c.clustering.forEach((v, i) => expect(cl[i]).toBeCloseTo(v, 12));
      expect(averageClustering(A, c.n)).toBeCloseTo(c.avg_clustering, 12);
      expect(transitivity(A, c.n)).toBeCloseTo(c.transitivity, 12);
      const wc = weightedClustering(W, c.n, A);
      c.weighted_clustering.forEach((v, i) => expect(wc[i]).toBeCloseTo(v, 10));
      const ps = pathStats(A, c.n);
      expect(ps.charPath).toBeCloseTo(c.char_path, 12);
      expect(ps.efficiency).toBeCloseTo(c.global_efficiency, 12);
      expect(ps.connectedFraction).toBeCloseTo(c.connected_fraction, 12);
      expect(ps.giant).toBe(c.giant);
      expect(modularity(A, c.n, c.partition)).toBeCloseTo(c.modularity_partition, 12);
      // Louvain: deterministic visiting order, so the partition can differ from networkx's
      // (random order); its modularity should be about as high.
      const q = modularity(A, c.n, louvain(A, c.n));
      expect(q).toBeGreaterThan(c.louvain_q_networkx - 0.03);
      const T = maximumSpanningTree(W, c.n);
      const mst: number[][] = [];
      for (let i = 0; i < c.n; i++) for (let j = i + 1; j < c.n; j++) if (T[i * c.n + j]) mst.push([i, j]);
      expect(mst).toEqual(c.mst);
    });
  }
});

describe('null models', () => {
  it('degree-preserving rewiring keeps every degree and the edge count', () => {
    const n = 40;
    const A = randomGraph(n, 150, rng(3));
    const R = rewireDegreePreserving(A, n, rng(4), 10);
    expect(Array.from(degrees(R, n))).toEqual(Array.from(degrees(A, n)));
    expect(nEdges(R, n)).toBe(150);
    let changed = 0;
    for (let i = 0; i < n * n; i++) changed += A[i] !== R[i] ? 1 : 0;
    expect(changed).toBeGreaterThan(100);
  });

  it('a ring lattice has the textbook clustering 3(k − 2) / 4(k − 1)', () => {
    const n = 100;
    const k = 10;
    const A = ringLattice(n, k);
    expect(averageClustering(A, n)).toBeCloseTo((3 * (k - 2)) / (4 * (k - 1)), 12);
    expect(nEdges(A, n)).toBe((n * k) / 2);
  });

  it('Watts–Strogatz: small p keeps clustering high and shortens paths', () => {
    const n = 200;
    const k = 10;
    const lattice = ringLattice(n, k);
    const C0 = averageClustering(lattice, n);
    const L0 = pathStats(lattice, n).charPath;
    const A = wattsStrogatz(n, k, 0.05, rng(7));
    expect(nEdges(A, n)).toBe((n * k) / 2);
    expect(averageClustering(A, n) / C0).toBeGreaterThan(0.7);
    expect(pathStats(A, n).charPath / L0).toBeLessThan(0.45);
  });

  it('a random graph is not small-world (sigma near 1); a WS graph is', () => {
    const n = 100;
    const r = rng(11);
    const sr = smallWorld(randomGraph(n, 400, r), n, r, 5);
    expect(sr.sigma).toBeGreaterThan(0.8);
    expect(sr.sigma).toBeLessThan(1.25);
    const sw = smallWorld(wattsStrogatz(n, 8, 0.1, r), n, r, 5);
    expect(sw.sigma).toBeGreaterThan(2);
  });
});

describe('volume-conduction simulation', () => {
  it('crossMeasures matches NumPy', async () => {
    const { crossMeasures } = await import('../../../components/demos/conn/gmSim');
    const re: Float64Array[] = [];
    const im: Float64Array[] = [];
    for (let c = 0; c < 6; c++) {
      re.push(Float64Array.from({ length: 50 }, (_, t) => Math.cos(0.37 * c * t + 0.1 * c)));
      im.push(Float64Array.from({ length: 50 }, (_, t) => Math.sin(0.11 * c * c * t + 0.3)));
    }
    const out = crossMeasures(re, im);
    const ref = (fixture as unknown as { cross: { coh: number[]; wpli: number[] } }).cross;
    ref.coh.forEach((v, k) => expect(out.coh[k]).toBeCloseTo(v, 10));
    ref.wpli.forEach((v, k) => expect(out.wpli[k]).toBeCloseTo(v, 10));
  });

  it('one source and no noise: coherence 1 everywhere, wPLI 0', async () => {
    const { simulateIndependent } = await import('../../../components/demos/conn/gmSim');
    const G = Float64Array.from({ length: 4 * 3 }, (_, k) => [1, -2, 0.5, 3, 1, -1, 2, 0, 1, -6, 1, -0.5][k]);
    const out = simulateIndependent(G, 4, 3, { nSources: 1, snr: Infinity, seed: 2 });
    for (let i = 0; i < 4; i++)
      for (let j = 0; j < 4; j++) {
        expect(out.coh[i * 4 + j]).toBeCloseTo(1, 6);
        expect(out.wpli[i * 4 + j]).toBe(0);
      }
  });
});
