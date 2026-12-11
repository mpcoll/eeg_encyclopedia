import { describe, expect, it } from 'vitest';
import fixture from './fixtures/tfce_mne.json';
import {
  clusterTest,
  signFlips,
  spatioTemporalAdjacency,
  tfceScores,
  tfceTest,
  timeAdjacency,
  ttest1samp,
  type Tail,
} from '../tfce';
import { ERPCORE_NEIGHBORS } from '../../data/erpcoreAdjacency';

// Fixtures: data/scripts/make_tfce_fixtures.py (MNE-Python 1.13, exact sign-flip enumeration).

type Case = {
  name: string;
  kind: '1d' | 'st';
  threshold: number | { start: number; step: number; e_power?: number; h_power?: number };
  tail: Tail;
  t_obs: number[];
  p: number[];
  H0: number[];
  clusters?: number[][];
};

const cases = fixture.cases as Case[];
const X1 = fixture.X1 as number[][];
const X2 = fixture.X2 as number[][];
const [, nT2] = fixture.shape2 as number[];
const adj1 = timeAdjacency(X1[0].length);
const adj2 = spatioTemporalAdjacency(nT2, ERPCORE_NEIGHBORS);

function close(a: ArrayLike<number>, b: ArrayLike<number>, tol: number) {
  expect(a.length).toBe(b.length);
  let worst = 0;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]) / Math.max(1, Math.abs(b[i])));
  expect(worst).toBeLessThan(tol);
}

describe('tfce vs MNE', () => {
  it('uses the adjacency MNE found', () => {
    expect(fixture.neighbors).toEqual(ERPCORE_NEIGHBORS);
  });

  for (const c of cases) {
    it(c.name, () => {
      const X = c.kind === '1d' ? X1 : X2;
      const adj = c.kind === '1d' ? adj1 : adj2;
      if (typeof c.threshold === 'object') {
        const opts = {
          start: c.threshold.start,
          step: c.threshold.step,
          E: c.threshold.e_power ?? 0.5,
          H: c.threshold.h_power ?? 2,
          tail: c.tail,
        };
        const t = ttest1samp(X);
        const sc = tfceScores(t, adj, opts);
        close(Array.from(sc, (v, i) => v * Math.sign(t[i])), c.t_obs, 1e-8);
        const res = tfceTest(X, adj, { ...opts, nPermutations: 1e7 });
        close(res.tfce, c.t_obs, 1e-8);
        close(res.H0, c.H0, 1e-8);
        close(res.p, c.p, 1e-12);
      } else {
        const res = clusterTest(X, adj, c.threshold, { tail: c.tail, nPermutations: 1e7 });
        close(res.t, c.t_obs, 1e-8);
        const mine = res.clusters.map((cl) => cl.indices).sort((a, b) => a[0] - b[0]);
        const theirs = (c.clusters ?? []).map((cl) => [...cl].sort((a, b) => a - b));
        // MNE lists clusters positive first then negative; compare as sets with their p-values
        const pTheirs = new Map(theirs.map((cl, i) => [cl.join(','), c.p[i]]));
        expect(mine.map((m) => m.join(',')).sort()).toEqual(theirs.map((m) => m.join(',')).sort());
        // With tail 1, MNE's enumeration contains the unflipped data twice; its second copy is
        // recomputed with a different summation order and can land a rounding error below the
        // observed mass, so MNE may count it one fewer time (a difference of one permutation).
        const tol = c.tail === 1 ? 1 / c.H0.length + 1e-12 : 1e-12;
        res.clusters.forEach((cl, i) => expect(Math.abs(res.p[i] - pTheirs.get(cl.indices.join(','))!)).toBeLessThanOrEqual(tol));
        close(res.H0, c.H0, 1e-8);
      }
    });
  }
});

describe('signFlips', () => {
  it('enumerates distinct flips', () => {
    expect(signFlips(5, 'all', 0)).toHaveLength(15);
    expect(signFlips(5, 'all', 1)).toHaveLength(31);
    const r = signFlips(20, 200, 0, 3);
    expect(r).toHaveLength(199);
    expect(new Set(r.map((s) => s.join())).size).toBe(199);
  });
});
