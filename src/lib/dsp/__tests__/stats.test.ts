import { describe, expect, it } from 'vitest';
import { tTestInd, tTestRel } from '../stats';

// Reference values from scipy.stats.ttest_ind / ttest_rel.
const a = [1.2, 2.3, 0.7, 3.1, 2.2, 1.9, 2.8];
const b = [0.4, 1.1, 1.5, 0.2, 1.9, 0.8, 1.0];

describe('t-tests match scipy', () => {
  it('independent samples', () => {
    const r = tTestInd(a, b);
    expect(r.df).toBe(12);
    expect(r.t).toBeCloseTo(2.666768607185569, 10);
    expect(r.p).toBeCloseTo(0.02053300661785332, 8);
  });
  it('paired samples', () => {
    const r = tTestRel(a, b);
    expect(r.df).toBe(6);
    expect(r.t).toBeCloseTo(2.3809974666450637, 10);
    expect(r.p).toBeCloseTo(0.054693654924806455, 8);
  });
});
