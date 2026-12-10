import { describe, expect, it } from 'vitest';
import fixture from './fixtures/toy_inverse_mne.json';
import { inv } from '../ica';
import { gaussian, rng } from '../random';
import {
  apply,
  bump,
  discrepancy,
  fewDipoles,
  gaussPrior,
  gaussSolve,
  grid2D,
  gridLeadfield,
  l1Solve,
  loretaCov,
  maxAlpha,
  norm,
  nullProject,
  sub,
  svd,
  toyLeadfield,
  unitNoise,
} from '../toyInverse';

const maxAbs = (x: ArrayLike<number>) => Math.max(...Array.from(x, Math.abs));
const argmaxAbs = (x: ArrayLike<number>) => {
  let k = 0;
  for (let i = 0; i < x.length; i++) if (Math.abs(x[i]) > Math.abs(x[k])) k = i;
  return k;
};

// Reference values from data/scripts/make_toy_inverse_fixtures.py (MNE-Python 1.13).
describe('toy leadfield matches MNE', () => {
  const L = toyLeadfield(16);
  it('arc leadfield', () => {
    const ref = fixture.L16 as number[][];
    const scale = maxAbs(ref.flat());
    ref.forEach((row, i) => row.forEach((v, j) => expect(Math.abs(L[i][j] - v) / scale).toBeLessThan(1e-5)));
  });
  it('singular values and rank', () => {
    const s = svd(L);
    expect(s.rank).toBe(15);
    (fixture.s16 as number[]).forEach((v, k) => expect(Math.abs(s.s[k] - v) / v).toBeLessThan(1e-4));
  });
  it('grid leadfield', () => {
    const g = grid2D();
    const Lg = gridLeadfield(g, 32);
    const ref = fixture.grid_L32 as number[][];
    const scale = maxAbs(ref.flat());
    (fixture.grid_pos as number[][]).forEach((p, c) => {
      const k = Array.from(g.x).findIndex((x, i) => Math.abs(x - p[0]) < 1e-9 && Math.abs(g.z[i] - p[2]) < 1e-9);
      expect(k).toBeGreaterThanOrEqual(0);
      for (let i = 0; i < 32; i++) expect(Math.abs(Lg[i][k] - ref[i][c]) / scale).toBeLessThan(1e-5);
    });
  });
  it('minimum-norm estimate', () => {
    const j = new Float64Array(61);
    j[42] = 10;
    const p = gaussPrior(L, null);
    const e = gaussSolve(p, apply(L, j), fixture.mne_lambda_rel * p.values[0]);
    const ref = fixture.mne_est as number[];
    const scale = maxAbs(ref);
    ref.forEach((v, i) => expect(Math.abs(e[i] - v) / scale).toBeLessThan(1e-4));
  });
});

describe('null space and priors', () => {
  const L = toyLeadfield(16);
  const s = svd(L);
  it('null-space patterns produce no data', () => {
    const j0 = nullProject(s.V, bump(-16, 0.004));
    expect(norm(j0)).toBeGreaterThan(0.1);
    expect(maxAbs(apply(L, j0)) / maxAbs(j0)).toBeLessThan(1e-10);
  });
  it('lambda = 0 fits noisy data exactly; the discrepancy principle fits it to the noise', () => {
    const j = new Float64Array(61);
    j[30] = 10;
    const noise = unitNoise(16, gaussian(rng(1))).map((v) => v * 0.1);
    const d = apply(L, j).map((v, i) => v + noise[i]);
    const p = gaussPrior(L, null);
    expect(norm(sub(d, apply(L, gaussSolve(p, d, 0))))).toBeLessThan(1e-8);
    const res = (lam: number) => norm(sub(d, apply(L, gaussSolve(p, d, lam))));
    const lam = discrepancy(res, norm(noise), 1e-12 * p.values[0], 10 * p.values[0]);
    expect(Math.abs(res(lam) - norm(noise)) / norm(noise)).toBeLessThan(1e-6);
  });
  it('L1 satisfies the optimality conditions', () => {
    const j = new Float64Array(61);
    j[18] = 10;
    j[36] = 7;
    const d = apply(L, j);
    const alpha = 0.05 * maxAlpha(L, d);
    const x = l1Solve(L, d, alpha, { iters: 20000 });
    const r = sub(d, apply(L, x));
    for (let n = 0; n < 61; n++) {
      let g = 0;
      for (let i = 0; i < 16; i++) g += L[i][n] * r[i];
      if (Math.abs(x[n]) > 1e-6) expect(Math.abs(g - alpha * Math.sign(x[n])) / alpha).toBeLessThan(1e-3);
      else expect(Math.abs(g)).toBeLessThanOrEqual(alpha * (1 + 1e-3));
    }
  });
  it('the few-dipole fit recovers noise-free point sources', () => {
    const j = new Float64Array(61);
    j[18] = 10;
    j[36] = 7;
    const fd = fewDipoles(L, apply(L, j), 1e-9);
    expect(fd.cols).toEqual([18, 36]);
    expect(fd.j[18]).toBeCloseTo(10, 6);
    expect(fd.j[36]).toBeCloseTo(7, 6);
  });
});

describe('LORETA on the 2D slice', () => {
  const g = grid2D();
  const L = gridLeadfield(g, 32);
  const mn = gaussPrior(L, null);
  const lo = gaussPrior(L, loretaCov(L, g, inv));
  it('finds a deep source that minimum norm puts near the surface', () => {
    const k = Array.from(g.x).findIndex((x, i) => Math.abs(x) < 1e-9 && Math.abs(g.z[i] - 0.04) < 1e-9); // 5 cm deep
    const j = new Float64Array(g.x.length);
    j[k] = 10;
    const d = apply(L, j);
    const pkMn = argmaxAbs(gaussSolve(mn, d, 1e-10 * mn.values[0]));
    const pkLo = argmaxAbs(gaussSolve(lo, d, 1e-10 * lo.values[0]));
    const depth = (i: number) => 0.09 - Math.hypot(g.x[i], g.z[i]);
    expect(depth(pkMn)).toBeLessThan(0.025);
    expect(Math.hypot(g.x[pkLo] - g.x[k], g.z[pkLo] - g.z[k])).toBeLessThanOrEqual(0.0051);
  });
});
