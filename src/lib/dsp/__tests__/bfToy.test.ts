import { describe, expect, it } from 'vitest';
import fixture from './fixtures/bf_toy.json';
import { beamPattern, column, dataCov, filterOutput, fixedWeights, lcmvWeights, outputPower, solveSpd, sourceTimeCourses, type TwoSources } from '../bfToy';
import { toyLeadfield } from '../toyInverse';

type Parts = { gain1: number; gain2: number; target: number; second: number; cross: number; noise: number; total: number };
const fx = fixture as unknown as {
  L: number[][];
  cases: (TwoSources & { w_lcmv: number[]; w_fixed: number[]; pattern_lcmv: number[]; pattern_fixed: number[]; out_lcmv: Parts; out_fixed: Parts })[];
  tc: { n: number; fs: number; rho: number; s1: number[]; s2: number[] };
};

const L = toyLeadfield(32);
const maxAbs = (x: ArrayLike<number>) => Math.max(...Array.from(x, Math.abs));
const close = (a: ArrayLike<number>, b: ArrayLike<number>, tol: number) => {
  for (let i = 0; i < a.length; i++) expect(Math.abs(a[i] - b[i])).toBeLessThan(tol);
};

describe('toy beamformer, against NumPy with MNE’s leadfield', () => {
  it('uses the same leadfield as MNE (to 0.1% of its largest value)', () => {
    const tol = 1e-3 * maxAbs(fx.L.flat());
    fx.L.forEach((row, i) => close(L[i], row, tol));
  });

  for (const c of fx.cases) {
    const p: TwoSources = { target: c.target, second: c.second, a1: c.a1, a2: c.a2, rho: c.rho, sigma: c.sigma };
    it(`weights, beam patterns and output power, target ${c.target}, second ${c.second}, ρ = ${c.rho}`, () => {
      const C = dataCov(L, p);
      const g = column(L, p.target);
      const wl = lcmvWeights(C, g);
      const wf = fixedWeights(g);
      close(wl, c.w_lcmv, 5e-3 * maxAbs(c.w_lcmv));
      close(wf, c.w_fixed, 5e-3 * maxAbs(c.w_fixed));
      close(beamPattern(L, wl), c.pattern_lcmv, 5e-3);
      close(beamPattern(L, wf), c.pattern_fixed, 5e-3);
      for (const [w, ref] of [
        [wl, c.out_lcmv],
        [wf, c.out_fixed],
      ] as const) {
        const o = outputPower(L, w, p);
        expect(o.gain1).toBeCloseTo(1, 10);
        expect(o.gain2).toBeCloseTo(ref.gain2, 2);
        for (const k of ['target', 'second', 'cross', 'noise', 'total'] as const) expect(Math.abs(o[k] - ref[k])).toBeLessThan(5e-3 * Math.max(1, Math.abs(ref[k])));
        expect(o.target + o.second + o.cross + o.noise).toBeCloseTo(o.total, 10);
      }
    });
  }

  it('builds the source time courses as in NumPy, with exactly the requested correlation', () => {
    const { s1, s2 } = sourceTimeCourses(fx.tc.n, fx.tc.fs, fx.tc.rho);
    close(s1, fx.tc.s1, 1e-9);
    close(s2, fx.tc.s2, 1e-9);
    const n = s1.length;
    const m = (x: ArrayLike<number>) => Array.from(x).reduce((a, b) => a + b, 0) / n;
    const dot = Array.from(s1).reduce((a, v, i) => a + v * s2[i], 0) / n;
    expect(m(s1)).toBeCloseTo(0, 12);
    expect(m(s2)).toBeCloseTo(0, 12);
    expect(dot).toBeCloseTo(fx.tc.rho, 12);
  });
});

describe('toy beamformer properties', () => {
  const p: TwoSources = { target: 25, second: 35, a1: 10, a2: 20, rho: 0, sigma: 0.5 };

  it('solves symmetric positive-definite systems', () => {
    const C = dataCov(L, p);
    const b = column(L, 10);
    const x = solveSpd(C, b);
    for (let i = 0; i < 32; i++) {
      let s = 0;
      for (let k = 0; k < 32; k++) s += C[i * 32 + k] * x[k];
      expect(s).toBeCloseTo(b[i], 10);
    }
  });

  it('nulls an uncorrelated second source and passes the target with gain one; the fixed filter does not', () => {
    const C = dataCov(L, p);
    const g = column(L, p.target);
    expect(Math.abs(outputPower(L, lcmvWeights(C, g), p).gain2)).toBeLessThan(0.01);
    expect(outputPower(L, fixedWeights(g), p).gain2).toBeGreaterThan(0.3);
  });

  it('cancels the target when the second source is perfectly correlated with it', () => {
    const q = { ...p, rho: 0.999 };
    const o = outputPower(L, lcmvWeights(dataCov(L, q), column(L, q.target)), q);
    expect(o.total).toBeLessThan(0.05 * q.a1 * q.a1);
    expect(o.gain2).toBeCloseTo((-q.rho * q.a1) / q.a2, 1);
  });

  it('gives an output that is the gain-weighted sum of the sources plus noise of the predicted size', () => {
    const { s1, s2 } = sourceTimeCourses(2000, 250, 0.3);
    const q = { ...p, rho: 0.3 };
    const w = lcmvWeights(dataCov(L, q), column(L, q.target));
    const o = outputPower(L, w, q);
    const clean = filterOutput(L, w, { ...q, sigma: 0 }, s1, s2);
    clean.forEach((v, t) => expect(v).toBeCloseTo(q.a1 * o.gain1 * s1[t] + q.a2 * o.gain2 * s2[t], 9));
    const noisy = filterOutput(L, w, q, s1, s2, 7);
    const resid = noisy.map((v, t) => v - clean[t]);
    const varN = resid.reduce((a, v) => a + v * v, 0) / resid.length;
    expect(varN / o.noise).toBeGreaterThan(0.85);
    expect(varN / o.noise).toBeLessThan(1.15);
  });
});
