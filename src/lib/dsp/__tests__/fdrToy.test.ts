import { describe, expect, it } from 'vitest';
import fixtureJson from './fixtures/fdr_toy.json';
import { errorRates, experiment, harmonic, outcome, PROCEDURES, rankThreshold, type Procedure } from '../fdrToy';

interface ExpCase {
  m: number;
  k: number;
  delta: number;
  seed: number;
  alpha: number;
  z: number[];
  p: number[];
  outcomes: Record<Procedure, { R: number; V: number }>;
}
interface RateCase {
  m: number;
  k: number;
  delta: number;
  n_exp: number;
  alpha: number;
  seed: number;
  rates: Record<Procedure, { fwer: number; fdr: number; power: number | null; meanR: number }>;
}
const fixture = fixtureJson as unknown as { experiments: ExpCase[]; rates: RateCase[] };

describe('one experiment vs numpy, scipy and statsmodels', () => {
  for (const c of fixture.experiments) {
    it(`m = ${c.m}, k = ${c.k}, δ = ${c.delta}, α = ${c.alpha}`, () => {
      const e = experiment({ m: c.m, k: c.k, delta: c.delta }, c.seed);
      e.z.forEach((v, i) => expect(v).toBeCloseTo(c.z[i], 12));
      e.p.forEach((v, i) => expect(Math.abs(v - c.p[i])).toBeLessThan(1e-12 + 1e-9 * c.p[i]));
      for (const q of PROCEDURES) expect(outcome(e.p, e.isTrue, q, c.alpha)).toEqual(c.outcomes[q]);
    });
  }
});

describe('error rates over simulated experiments vs the Python port', () => {
  for (const c of fixture.rates) {
    it(`m = ${c.m}, k = ${c.k}, δ = ${c.delta}, ${c.n_exp} experiments`, () => {
      const r = errorRates({ m: c.m, k: c.k, delta: c.delta }, c.n_exp, c.alpha, c.seed);
      for (const q of PROCEDURES) {
        const f = c.rates[q];
        expect(r[q].fwer).toBeCloseTo(f.fwer, 12);
        expect(r[q].fdr).toBeCloseTo(f.fdr, 12);
        expect(r[q].meanR).toBeCloseTo(f.meanR, 12);
        if (f.power === null) expect(r[q].power).toBeNaN();
        else expect(r[q].power).toBeCloseTo(f.power, 12);
      }
    });
  }
});

describe('rank thresholds', () => {
  const m = 100;
  const a = 0.05;
  it('Holm starts at Bonferroni and ends at α; BH ends at α; BY is BH over the harmonic sum', () => {
    expect(rankThreshold('holm', 1, m, a)).toBeCloseTo(rankThreshold('bonferroni', 1, m, a), 15);
    expect(rankThreshold('holm', m, m, a)).toBeCloseTo(a, 15);
    expect(rankThreshold('fdr_bh', 1, m, a)).toBeCloseTo(a / m, 15);
    expect(rankThreshold('fdr_bh', m, m, a)).toBeCloseTo(a, 15);
    expect(rankThreshold('fdr_by', 37, m, a) * harmonic(m)).toBeCloseTo(rankThreshold('fdr_bh', 37, m, a), 15);
  });
  it('the number BH declares is the largest rank whose p is under its line', () => {
    const e = experiment({ m: 100, k: 20, delta: 3 }, 1);
    const sorted = Array.from(e.p).sort((x, y) => x - y);
    let kStar = 0;
    sorted.forEach((p, i) => {
      if (p <= rankThreshold('fdr_bh', i + 1, 100, a)) kStar = i + 1;
    });
    expect(outcome(e.p, e.isTrue, 'fdr_bh', a).R).toBe(kStar);
  });
});
