import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { chi2df1Upper, crossProducts, fitCrossedLmm, profiledDeviance, type CrossedLmmData } from '../crossedLmm';
import { deltaPosterior, jzsBf10, meanPosterior } from '../bayesStats';
import { nctCdf, nForPower, pairedEffect, powerOneSample, tQuantileP } from '../effectSize';
import { n170ItemData, n170Design } from '../../../components/demos/stats/mmData';

const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/stats_y.json'), 'utf8'));
const root = resolve(__dirname, '../../../../');
const items = JSON.parse(readFileSync(resolve(root, 'public/data/mm_n170_items.json'), 'utf8'));

const rel = (a: number, b: number) => Math.abs(a - b) / Math.max(1e-12, Math.abs(b));

describe('crossed LMM: dense NumPy likelihood on simulated data', () => {
  const s = fx.sim_lmm;
  const n = s.y.length;
  const X = new Float64Array(n * 2);
  for (let i = 0; i < n; i++) {
    X[2 * i] = 1;
    X[2 * i + 1] = s.c[i];
  }
  const d: CrossedLmmData = {
    y: s.y,
    X,
    p: 2,
    terms: [
      { name: 's', group: s.s, nLevels: 12 },
      { name: 'sc', group: s.s, nLevels: 12, covariate: s.c },
      { name: 'item', group: s.item, nLevels: 16 },
    ],
  };
  const cp = crossProducts(d);
  it('profiled deviance at fixed θ (REML and ML)', () => {
    s.fixed_theta.forEach((th: number[], k: number) => {
      expect(profiledDeviance(cp, th, true)!.deviance).toBeCloseTo(s.dev_reml_fixed[k], 8);
      expect(profiledDeviance(cp, th, false)!.deviance).toBeCloseTo(s.dev_ml_fixed[k], 8);
    });
  });
  for (const key of ['reml', 'ml'] as const) {
    it(`optimum (${key})`, () => {
      const f = fitCrossedLmm(cp, { reml: key === 'reml' });
      const o = s[`opt_${key}`];
      expect(f.deviance).toBeCloseTo(o.deviance, 5);
      f.theta.forEach((t, k) => expect(t).toBeCloseTo(o.theta[k], 3));
      f.beta.forEach((b, k) => expect(b).toBeCloseTo(o.beta[k], 5));
      f.se.forEach((b, k) => expect(b).toBeCloseTo(o.se[k], 4));
      expect(f.sigma2).toBeCloseTo(o.sigma2, 4);
    });
  }
  it('likelihood-ratio test of the condition effect', () => {
    const full = fitCrossedLmm(cp, { reml: false });
    const X0 = new Float64Array(n).fill(1);
    const red = fitCrossedLmm({ ...d, X: X0, p: 1 }, { reml: false });
    expect(red.deviance).toBeCloseTo(s.opt_ml_null.deviance, 5);
    const chi2 = red.deviance - full.deviance;
    expect(chi2).toBeCloseTo(s.lrt.chi2, 4);
    expect(chi2df1Upper(chi2)).toBeCloseTo(s.lrt.p, 5);
  });
});

describe('crossed LMM on the real N170 items matches statsmodels MixedLM', () => {
  const data = n170ItemData(items);
  const m = fx.n170_lmm;
  it('data', () => expect(data.n).toBe(m.n));
  it('participant intercept only (statsmodels grouped form) and its likelihood-ratio test', () => {
    const f = fitCrossedLmm(n170Design(data, 'intercept'), { reml: true });
    f.beta.forEach((b, k) => expect(b).toBeCloseTo(m.int_reml.beta[k], 3));
    f.se.forEach((b, k) => expect(rel(b, m.int_reml.se[k])).toBeLessThan(2e-3));
    expect(rel(f.variances[0], m.int_reml.vc[0])).toBeLessThan(1e-2);
    expect(rel(f.sigma2, m.int_reml.scale)).toBeLessThan(1e-3);
    const ml1 = fitCrossedLmm(n170Design(data, 'intercept'), { reml: false });
    const ml0 = fitCrossedLmm(n170Design(data, 'intercept', false), { reml: false });
    expect(ml1.logLik).toBeCloseTo(m.int_lrt.llf1, 2);
    expect(ml0.deviance - ml1.deviance).toBeCloseTo(m.int_lrt.chi2, 2);
  });
  const cases = [
    ['slope_reml', 'slope', true],
    ['crossed_reml', 'crossed', true],
    ['slope_ml', 'slope', false],
    ['crossed_ml', 'crossed', false],
  ] as const;
  for (const [key, model, reml] of cases) {
    it(key, () => {
      const f = fitCrossedLmm(n170Design(data, model), { reml });
      const o = m[key];
      f.beta.forEach((b, k) => expect(b).toBeCloseTo(o.beta[k], 3));
      f.se.forEach((b, k) => expect(rel(b, o.se[k])).toBeLessThan(2e-3));
      expect(rel(f.sigma2, o.scale)).toBeLessThan(1e-3);
      // statsmodels orders variance components alphabetically: i, s, sc
      const order = model === 'crossed' ? [2, 0, 1] : [0, 1];
      o.vc.forEach((v: number, k: number) => expect(rel(f.variances[order[k]], v)).toBeLessThan(2e-2));
      if (!reml) expect(f.logLik).toBeGreaterThan(o.llf - 1e-3); // at least as good an optimum
      if (!reml) expect(f.logLik).toBeCloseTo(o.llf, 2);
    });
  }
});

describe('JZS Bayes factor matches pingouin.bayesfactor_ttest', () => {
  it('grid of t, n and r', () => {
    for (const [t, n, r, bf] of fx.bayes_grid) expect(rel(jzsBf10(t, n, r), bf)).toBeLessThan(2e-4);
  });
  it('coarse integration step used in simulations stays within 1%', () => {
    for (const [t, n, r, bf] of fx.bayes_grid) expect(rel(jzsBf10(t, n, r, { step: 0.1, uMin: -8, uMax: 22 }), bf)).toBeLessThan(1e-2);
  });
  it('posterior grid integrates to the same Bayes factor', () => {
    for (const [t, n, r, bf] of fx.bayes_grid) {
      if (Math.abs(t) > 7) continue;
      expect(rel(deltaPosterior(t, n, r).bf10, bf)).toBeLessThan(5e-3);
    }
  });
  it('ERP CORE effects', () => {
    for (const v of Object.values(fx.paired) as { t: number; n: number; bf10: number; bf10_r1: number }[]) {
      expect(rel(jzsBf10(v.t, v.n), v.bf10)).toBeLessThan(2e-4);
      expect(rel(jzsBf10(v.t, v.n, 1), v.bf10_r1)).toBeLessThan(2e-4);
    }
  });
  it('Jeffreys posterior of the mean equals the t interval', () => {
    const v = fx.paired.n170;
    const mp = meanPosterior(v.mean, Math.abs(v.mean / v.dz), v.n, 0.5);
    expect(mp.ci[0]).toBeCloseTo(v.ci_mean[0], 6);
    expect(mp.ci[1]).toBeCloseTo(v.ci_mean[1], 6);
  });
});

describe('noncentral t, power and sample size match SciPy / statsmodels', () => {
  it('nct CDF', () => {
    for (const [t, df, nc, p] of fx.nct_cdf) expect(nctCdf(t, df, nc)).toBeCloseTo(p, 9);
  });
  it('t quantiles', () => {
    for (const [p, df, q] of fx.t_ppf) expect(tQuantileP(p, df)).toBeCloseTo(q, 8);
  });
  it('TTestPower.power', () => {
    for (const [d, n, a, pw] of fx.power) expect(powerOneSample(d, n, a)).toBeCloseTo(pw, 8);
  });
  it('TTestPower.solve_power', () => {
    for (const [d, pw, a, n] of fx.solve_power) expect(nForPower(d, pw, a)).toBeCloseTo(n, 4);
  });
});

describe('paired effect sizes of the ERP CORE authors’ scores', () => {
  for (const p of ['n170', 'mmn', 'n2pc', 'n400', 'p3', 'lrp', 'ern']) {
    it(p, () => {
      const m = JSON.parse(readFileSync(resolve(root, `public/data/erpcore_${p}.json`), 'utf8'));
      const par: number[][] = m.authors_scores.mean_amp_parents;
      const e = pairedEffect(
        par.map((r) => r[0]),
        par.map((r) => r[1]),
      );
      const o = fx.paired[p];
      expect(e.t).toBeCloseTo(o.t, 9);
      expect(e.dz).toBeCloseTo(o.dz, 10);
      expect(e.dav).toBeCloseTo(o.dav, 10);
      expect(e.gav).toBeCloseTo(o.gav, 10);
      expect(e.drm).toBeCloseTo(o.drm, 10);
      expect(e.partialEta2).toBeCloseTo(o.eta2p, 10);
      expect(e.ciMean[0]).toBeCloseTo(o.ci_mean[0], 8);
      expect(e.ciMean[1]).toBeCloseTo(o.ci_mean[1], 8);
      expect(e.ciDz[0]).toBeCloseTo(o.ci_dz[0], 6);
      expect(e.ciDz[1]).toBeCloseTo(o.ci_dz[1], 6);
      expect(nForPower(e.dz, 0.8)).toBeCloseTo(o.n80, 4);
    });
  }
});
