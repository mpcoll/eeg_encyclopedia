import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  adjacencyFromEdges,
  clusterPermTest1samp,
  clusterPermTestInd,
  correctP,
  gridAdjacency,
  maxTTest1samp,
  signFlips,
  tfAdjacency,
  tIndependent,
  timeAdjacency,
  tOneSample,
  tPaired,
  tThreshold,
  tToP,
  type Tail,
} from '../massUnivariate';

const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/mass_univariate.json'), 'utf8'));

const close = (a: ArrayLike<number>, b: ArrayLike<number>, tol = 1e-9) => {
  expect(a.length).toBe(b.length);
  for (let i = 0; i < a.length; i++) expect(Math.abs(a[i] - b[i])).toBeLessThan(tol * Math.max(1, Math.abs(b[i])));
};

/** Compare our clusters (and p-values) with MNE's, ignoring order. */
function sameClusters(ours: { idx: number[] }[], pv: number[], ref: { idx: number[]; p: number }[]) {
  expect(ours.length).toBe(ref.length);
  const key = (idx: number[]) => idx.join(',');
  const refMap = new Map(ref.map((c) => [key(c.idx), c.p]));
  ours.forEach((c, i) => {
    expect(refMap.has(key(c.idx))).toBe(true);
    expect(pv[i]).toBeCloseTo(refMap.get(key(c.idx))!, 12);
  });
}

/**
 * Compare a cluster test with MNE's. Two-tailed: identical. One-tailed exact: MNE's last pattern
 * repeats the observed one where ours is the all-minus pattern (see signFlips), so H0 agrees except
 * its last entry, and each p must equal the count over our H0 and differ from MNE's by ≤ 1/N.
 */
function sameClusterTest(
  r: { t: Float64Array; clusters: { idx: number[]; stat: number }[]; pvals: number[]; H0: Float64Array },
  ref: { t: number[]; clusters: { idx: number[]; p: number }[]; H0: number[] },
  tail: Tail,
) {
  close(r.t, ref.t, 1e-10);
  if (tail === 0) {
    sameClusters(r.clusters, r.pvals, ref.clusters);
    close(r.H0, ref.H0, 1e-9);
    return;
  }
  const N = ref.H0.length;
  expect(r.H0.length).toBe(N);
  expect(Math.abs(ref.H0[N - 1] - ref.H0[0])).toBeLessThan(1e-9); // MNE's duplicate of the observed
  close(r.H0.subarray(0, N - 1), ref.H0.slice(0, N - 1), 1e-9);
  expect(r.clusters.length).toBe(ref.clusters.length);
  const refMap = new Map(ref.clusters.map((c) => [c.idx.join(','), c.p]));
  r.clusters.forEach((c, i) => {
    const pMne = refMap.get(c.idx.join(','));
    expect(pMne).toBeDefined();
    let k = 0;
    for (const h of r.H0) if (tail === 1 ? h >= c.stat : h <= c.stat) k++;
    expect(r.pvals[i]).toBeCloseTo(k / N, 12);
    expect(Math.abs(r.pvals[i] - pMne!)).toBeLessThanOrEqual(1 / N + 1e-12);
  });
}

describe('point-wise corrections vs statsmodels multipletests and MNE', () => {
  const p: number[] = fx.corrections.p;
  for (const m of ['bonferroni', 'holm', 'fdr_bh', 'fdr_by'] as const) {
    it(m, () => {
      const r = correctP(p, m, 0.05);
      close(r.pAdj, fx.corrections[m].pAdj, 1e-10);
      expect(Array.from(r.reject)).toEqual(fx.corrections[m].reject);
    });
  }
  it('MNE fdr_correction (indep = BH, negcorr = BY)', () => {
    close(correctP(p, 'fdr_bh').pAdj, fx.corrections.mne_fdr_indep.pAdj, 1e-10);
    expect(Array.from(correctP(p, 'fdr_bh').reject)).toEqual(fx.corrections.mne_fdr_indep.reject);
    close(correctP(p, 'fdr_by').pAdj, fx.corrections.mne_fdr_negcorr.pAdj, 1e-10);
    expect(Array.from(correctP(p, 'fdr_by').reject)).toEqual(fx.corrections.mne_fdr_negcorr.reject);
  });
});

describe('t statistics vs scipy', () => {
  const { A, B, C } = fx.tstats;
  it('one-sample, paired, independent and p-values', () => {
    close(tOneSample(A), fx.tstats.t1, 1e-10);
    close(tToP(tOneSample(A), A.length - 1, 0), fx.tstats.p1, 1e-8);
    close(tToP(tOneSample(A), A.length - 1, 1), fx.tstats.p1_greater, 1e-8);
    close(tToP(tOneSample(A), A.length - 1, -1), fx.tstats.p1_less, 1e-8);
    close(tPaired(A, B), fx.tstats.tpaired, 1e-10);
    close(tIndependent(A, C), fx.tstats.tind, 1e-10);
    close(tToP(tIndependent(A, C), A.length + C.length - 2, 0), fx.tstats.pind, 1e-8);
  });
  it('critical t', () => {
    expect(tThreshold(0.05, 9, 0)).toBeCloseTo(2.262157, 5);
    expect(tThreshold(0.05, 9, 1)).toBeCloseTo(1.833113, 5);
  });
});

describe('maxT vs mne.stats.permutation_t_test (exact sign flips)', () => {
  for (const tail of [0, 1, -1] as Tail[]) {
    it(`tail ${tail}`, () => {
      const r = maxTTest1samp(fx.maxt.X, { nPermutations: 100000, tail });
      expect(r.exact).toBe(true);
      close(r.t, fx.maxt[String(tail)].t, 1e-10);
      close(r.H0, fx.maxt[String(tail)].H0, 1e-9);
      close(r.p, fx.maxt[String(tail)].p, 1e-12);
    });
  }
  it('exact sign-flip counts as MNE', () => {
    expect(signFlips(10, 1e6, 0).nPermutations).toBe(512);
    expect(signFlips(10, 1e6, 1).nPermutations).toBe(1024);
    expect(signFlips(10, 100, 0).signs.length).toBe(99);
  });
});

describe('cluster permutation tests vs MNE (exact sign flips)', () => {
  it('1D time series, tails and mass / extent', () => {
    const X = fx.cluster1d.X;
    const adj = timeAdjacency(X[0].length);
    for (const tail of [0, 1, -1] as Tail[])
      for (const tp of [1, 0]) {
        const ref = fx.cluster1d[`${tail}_${tp}`];
        const r = clusterPermTest1samp(X, { threshold: ref.threshold, adjacency: adj, tail, nPermutations: 1e6, statistic: tp ? 'mass' : 'extent' });
        expect(r.exact).toBe(true);
        sameClusterTest(r, ref, tail);
      }
  });
  it('frequency × time grid (4-neighbour)', () => {
    const c = fx.cluster2d;
    const r = clusterPermTest1samp(c.X, { threshold: c.threshold, adjacency: tfAdjacency(c.nFreqs, c.nTimes), nPermutations: 1e6 });
    close(r.t, c.t, 1e-10);
    sameClusters(r.clusters, r.pvals, c.clusters);
    close(r.H0, c.H0, 1e-9);
  });
  it('channel × time with the ERP CORE adjacency (spatio_temporal_cluster_1samp_test)', () => {
    const s = fx.clusterST;
    const chanAdj = adjacencyFromEdges(s.channels.length, s.edges);
    const adj = gridAdjacency(s.channels.length, s.nTimes, chanAdj);
    for (const [tail, tp] of [[0, 1], [-1, 1], [0, 0]] as [Tail, number][]) {
      const ref = s[`${tail}_${tp}`];
      const r = clusterPermTest1samp(s.X, { threshold: ref.threshold, adjacency: adj, tail, nPermutations: 1e6, statistic: tp ? 'mass' : 'extent' });
      sameClusterTest(r, ref, tail);
    }
  });
  it('independent-samples test: t and clusters exact, p-values sensible', () => {
    const { A, C } = fx.tstats;
    const r = clusterPermTestInd(A, C, { threshold: 2, adjacency: timeAdjacency(A[0].length), nPermutations: 500, seed: 1 });
    close(r.t, fx.tstats.tind, 1e-10);
    expect(r.H0.length).toBe(500);
    for (const p of r.pvals) expect(p).toBeGreaterThan(0);
  });
  it('random (non-exact) flips with tail 0 never repeat a pattern or its mirror', () => {
    const { signs } = signFlips(12, 300, 0, 3);
    const keys = new Set(signs.map((v) => Array.from(v, (x) => (x * v[0] > 0 ? 1 : 0)).join('')));
    expect(keys.size).toBe(299);
  });
});
