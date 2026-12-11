import { describe, expect, it } from 'vitest';
import { meanInWindow } from '../../data/erpcore';
import { rng } from '../random';
import {
  attenuate,
  cronbachAlpha,
  differenceReliability,
  disattenuate,
  icc,
  oddEvenReliability,
  permutationSplitHalf,
  smeMean,
  spearmanBrown,
} from '../reliability';
import { fx, loadN170Trials } from './statsZShared';

const R = fx.reliability;

describe('ICC and alpha against pingouin', () => {
  it('matches all six ICC forms', () => {
    const res = icc(R.matrix);
    for (const k of ['icc1', 'icc2', 'icc3', 'icc1k', 'icc2k', 'icc3k'] as const) expect(res[k]).toBeCloseTo(R.icc[k], 10);
  });
  it("matches Cronbach's alpha (equal to ICC(3,k))", () => {
    expect(cronbachAlpha(R.matrix)).toBeCloseTo(R.alpha, 10);
    expect(cronbachAlpha(R.matrix)).toBeCloseTo(icc(R.matrix).icc3k, 10);
  });
});

describe('N170 single trials against numpy', () => {
  const d = loadN170Trials();
  const amps = d.subjects.map((s) => {
    const rec: Record<string, number[]> = {};
    for (const c of ['faces', 'cars']) rec[c] = s.trials[c].filter((_, i) => !s.flagged[c][i]).map((x) => meanInWindow(x, d.times, [110, 150]));
    return rec;
  });
  it('analytic SME per participant', () => {
    amps.forEach((a, i) => {
      expect(smeMean(a.faces)).toBeCloseTo(R.n170_sme.faces[i], 3);
      expect(smeMean(a.cars)).toBeCloseTo(R.n170_sme.cars[i], 3);
    });
  });
  it('odd-even split-half reliability for faces, cars and the difference', () => {
    const f = oddEvenReliability(amps.map((a) => ({ a: a.faces })));
    const c = oddEvenReliability(amps.map((a) => ({ a: a.cars })));
    const df = oddEvenReliability(amps.map((a) => ({ a: a.faces, b: a.cars })));
    expect(f.rSB).toBeCloseTo(R.n170_odd_even.faces.rSB, 6);
    expect(c.rSB).toBeCloseTo(R.n170_odd_even.cars.rSB, 6);
    expect(df.rSB).toBeCloseTo(R.n170_odd_even.diff.rSB, 6);
  });
  it('permutation split-half is near the odd-even value and reproducible', () => {
    const subj = amps.map((a) => ({ a: a.faces, b: a.cars }));
    const p1 = permutationSplitHalf(subj, 200, rng(3));
    const p2 = permutationSplitHalf(subj, 200, rng(3));
    expect(p1.estimate).toBe(p2.estimate);
    expect(Math.abs(p1.estimate - R.n170_odd_even.diff.rSB)).toBeLessThan(0.1);
    expect(p1.lo).toBeLessThan(p1.estimate);
    expect(p1.hi).toBeGreaterThan(p1.estimate);
  });
});

describe('classical test theory formulas', () => {
  it('Spearman–Brown', () => {
    expect(spearmanBrown(0.5)).toBeCloseTo(2 / 3, 12);
    expect(spearmanBrown(0.5, 4)).toBeCloseTo(0.8, 12);
  });
  it('attenuation round trip', () => {
    expect(disattenuate(attenuate(0.5, 0.6, 0.8), 0.6, 0.8)).toBeCloseTo(0.5, 12);
  });
  it('difference scores lose reliability when the components correlate', () => {
    expect(differenceReliability(0.9, 0.9, 1, 1, 0)).toBeCloseTo(0.9, 12);
    expect(differenceReliability(0.9, 0.9, 1, 1, 0.8)).toBeCloseTo(0.5, 12);
  });
});
