import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeTrials } from '../../data/erpcore';
import { fitLmm, groupMean, groupTrimmed, ols, olsMany } from '../mixedModel';
import { stDesign, stLmmGroups, stSubjects } from '../../../components/demos/glm/stData';
import { rng } from '../random';

const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/single_trial_trf.json'), 'utf8')).single_trial;
const root = resolve(__dirname, '../../../../');
const meta = JSON.parse(readFileSync(resolve(root, 'public/data/erpcore_p3_trials.json'), 'utf8'));
const buf = readFileSync(resolve(root, 'public/data/erpcore_p3_trials.bin')) as unknown as Uint8Array;
const data = decodeTrials(meta, new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2));
const subs = stSubjects(data);

describe('two-stage single-trial regression matches NumPy / SciPy', () => {
  it('participants', () => {
    expect(subs.map((s) => s.subject)).toEqual(fx.subjects);
  });
  it('per-participant OLS betas (cond × RT model) at 300 and 500 ms', () => {
    subs.forEach((s, i) => {
      const { X, p } = stDesign(s, 'cond*rt');
      const B = olsMany(X, s.trials, p);
      fx.times_idx.forEach((ti: number, k: number) => {
        for (let a = 0; a < 4; a++) expect(B[ti][a]).toBeCloseTo(fx.betas[i][k][a], 8);
      });
    });
  });
  it('OLS standard errors', () => {
    const s = subs[0];
    const { X, p } = stDesign(s, 'cond*rt');
    const g = stLmmGroups([s], data.times, [250, 350], 'cond*rt', 'rt')[0];
    const f = ols(X, g.y, p);
    for (let a = 0; a < 4; a++) {
      expect(f.beta[a]).toBeCloseTo(fx.ols_s0.beta[a], 9);
      expect(f.se[a]).toBeCloseTo(fx.ols_s0.se[a], 9);
    }
  });
  it('group mean and 20% trimmed mean (Yuen) of the RT slope at 300 ms', () => {
    const rt = fx.betas.map((b: number[][]) => b[0][2]);
    const m = groupMean(rt);
    expect(m.estimate).toBeCloseTo(fx.group_mean_rt300.estimate, 10);
    expect(m.se).toBeCloseTo(fx.group_mean_rt300.se, 10);
    expect(m.t).toBeCloseTo(fx.group_mean_rt300.t, 8);
    expect(m.ci[0]).toBeCloseTo(fx.group_mean_rt300.ci[0], 4);
    const t = groupTrimmed(rt, 0.2);
    expect(t.estimate).toBeCloseTo(fx.group_trimmed_rt300.estimate, 10);
    expect(t.se).toBeCloseTo(fx.group_trimmed_rt300.se, 10);
    expect(t.df).toBe(fx.group_trimmed_rt300.df);
    expect(t.ci[1]).toBeCloseTo(fx.group_trimmed_rt300.ci[1], 4);
  });
});

describe('linear mixed model matches statsmodels MixedLM', () => {
  const groups = stLmmGroups(subs, data.times, [250, 350], 'cond*rt', 'rt');
  it('REML', () => {
    const f = fitLmm(groups, 4, 2);
    for (let a = 0; a < 4; a++) {
      expect(f.beta[a]).toBeCloseTo(fx.lmm.fe[a], 3);
      expect(f.se[a]).toBeCloseTo(fx.lmm.gls_se[a], 3);
      expect(f.se[a] / fx.lmm.bse[a]).toBeCloseTo(1, 1); // statsmodels' joint-Hessian SE: within ~1%
    }
    expect(f.sigma2 / fx.lmm.scale).toBeCloseTo(1, 4);
    expect(f.D[0] / fx.lmm.cov_re[0][0]).toBeCloseTo(1, 2);
    expect(f.D[3] / fx.lmm.cov_re[1][1]).toBeCloseTo(1, 2);
    expect(f.D[1]).toBeCloseTo(fx.lmm.cov_re[0][1], 1);
    fx.lmm.re_first3.forEach((b: number[], i: number) => {
      expect(f.blup[i][0]).toBeCloseTo(b[0], 2);
      expect(f.blup[i][1]).toBeCloseTo(b[1], 2);
    });
  });
  it('ML', () => {
    const f = fitLmm(groups, 4, 2, { reml: false });
    for (let a = 0; a < 4; a++) {
      expect(f.beta[a]).toBeCloseTo(fx.lmm_ml.fe[a], 3);
      expect(f.se[a]).toBeCloseTo(fx.lmm_ml.gls_se[a], 3);
    }
    expect(f.sigma2 / fx.lmm_ml.scale).toBeCloseTo(1, 4);
  });
  it('subsampling keeps the requested number of trials per condition, deterministically', () => {
    const a = stSubjects(data, { perCondition: 10, rand: rng(5) });
    const b = stSubjects(data, { perCondition: 10, rand: rng(5) });
    expect(a[0].cond.length).toBe(20);
    expect(a[3].rt).toEqual(b[3].rt);
  });
});
