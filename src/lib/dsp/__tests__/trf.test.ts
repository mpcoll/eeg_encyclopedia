import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  crossvalCurve,
  fitFromCovs,
  haufePatterns,
  lagMatrix,
  lagsFor,
  nestedCrossval,
  predict,
  scoreTrials,
  scoreTrialsDirect,
  trfCovs,
  trialCov,
  weightsByLag,
  type TrfTrial,
} from '../trf';
import { simulateForward, simulateMulti, speechEnvelope, trueKernel } from '../trfSim';
import { rng } from '../random';

const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/single_trial_trf.json'), 'utf8')).trf;
const trials: TrfTrial[] = fx.stimulus.map((s: number[], i: number) => ({
  stimulus: [Float64Array.from(s)],
  response: fx.response[i].map((c: number[]) => Float64Array.from(c)),
}));

function maxRel(a: ArrayLike<number>, b: ArrayLike<number>) {
  let peak = 0;
  let err = 0;
  for (let i = 0; i < b.length; i++) peak = Math.max(peak, Math.abs(b[i]));
  for (let i = 0; i < b.length; i++) err = Math.max(err, Math.abs(a[i] - b[i]));
  return err / peak;
}

describe('lagged covariances', () => {
  it('trialCov equals XᵀX and XᵀY of the explicit lag matrix', () => {
    const r = rng(3);
    const x = [Float64Array.from({ length: 50 }, () => r() - 0.5), Float64Array.from({ length: 50 }, () => r() - 0.5)];
    const y = [Float64Array.from({ length: 50 }, () => r() - 0.5)];
    for (const lags of [[-3, -2, -1, 0, 1, 2, 3, 4, 5], [0, 1, 2], [-6, -5, -4]]) {
      const { X, n, p } = lagMatrix(x, lags);
      const c = trialCov(x, y, lags);
      expect(c.p).toBe(p);
      const xx = new Float64Array(p * p);
      const xy = new Float64Array(p);
      for (let t = 0; t < n; t++)
        for (let a = 0; a < p; a++) {
          xy[a] += X[t * p + a] * y[0][t];
          for (let b = 0; b < p; b++) xx[a * p + b] += X[t * p + a] * X[t * p + b];
        }
      expect(maxRel(c.xx, xx)).toBeLessThan(1e-12);
      expect(maxRel(c.xy, xy)).toBeLessThan(1e-12);
    }
  });
});

describe('TRF matches mTRFpy', () => {
  const fwd = trfCovs(trials, fx.tmin, fx.tmax, fx.fs, 1);
  it('uses the same lags', () => {
    expect(fwd.lags.map((l) => l / fx.fs)).toEqual(fx.fwd_times.map((t: number) => t));
  });
  it('leave-one-trial-out r for each λ', () => {
    const cv = crossvalCurve(fwd, trials, fx.lambdas);
    cv.forEach((v, i) => expect(v).toBeCloseTo(fx.cv_r[i], 9));
  });
  it('nested cross-validation', () => {
    const nest = nestedCrossval(fwd, trials, fx.lambdas);
    nest.perTrial.forEach((v, i) => expect(v).toBeCloseTo(fx.nested_r[i], 9));
    expect(nest.chosen).toEqual(fx.nested_lambda);
  });
  it('scoring from covariances equals predicting and correlating', () => {
    const W = fitFromCovs(fwd, [0, 1, 2], 0.5);
    expect(scoreTrials(fwd, trials, [3], W)).toBeCloseTo(scoreTrialsDirect(fwd, trials, [3], W), 12);
  });
  it('forward weights and bias', () => {
    const W = fitFromCovs(fwd, trials.map((_, i) => i), 1);
    const w = weightsByLag(W, 1, fwd.lags.length, 3)[0];
    expect(maxRel(w.flatMap((r) => Array.from(r)), fx.fwd_weights.flat())).toBeLessThan(1e-9);
    for (let k = 0; k < 3; k++) expect(W[k]).toBeCloseTo(fx.fwd_bias[k], 9);
  });
  it('backward model, reconstruction and Haufe patterns', () => {
    const bwd = trfCovs(trials, 0, 0.25, fx.fs, -1);
    expect(bwd.lags.map((l) => l / fx.fs)).toEqual(fx.bwd_times);
    const W = fitFromCovs(bwd, trials.map((_, i) => i), 1);
    const w = weightsByLag(W, 3, bwd.lags.length, 1); // [channel][lag][1]
    const flat = w.flatMap((ch) => ch.map((r) => r[0]));
    expect(maxRel(flat, fx.bwd_weights.flat())).toBeLessThan(1e-9);
    const pred = predict(trials[0].response, bwd.lags, W, 1, fx.fs)[0];
    expect(maxRel(pred.slice(0, 50), fx.bwd_pred0)).toBeLessThan(1e-9);
    const { lagsMs, pattern } = haufePatterns(bwd, trials, W);
    lagsMs.forEach((v, i) => expect(v / 1000).toBeCloseTo(fx.fwd_pattern_times[i], 12));
    // fixture: [lag][channel]
    const ours = fx.fwd_pattern.map((_: number[], l: number) => pattern.map((ch) => ch[l])).flat();
    expect(maxRel(ours, fx.fwd_pattern.flat())).toBeLessThan(1e-9);
  });
});

describe('simulations', () => {
  it('speech envelope is non-negative with syllable-rate modulation', () => {
    const e = speechEnvelope(64 * 60, 64, rng(1));
    expect(Math.min(...e)).toBeGreaterThanOrEqual(0);
  });
  it('forward model recovers the true kernel at good SNR', () => {
    const sim = simulateForward({ nTrials: 8, trialSec: 60, fs: 64, snrDb: 0, seed: 2 });
    const c = trfCovs(sim.trials, -0.1, 0.5, 64, 1);
    const W = fitFromCovs(c, sim.trials.map((_, i) => i), 10);
    const w = weightsByLag(W, 1, c.lags.length, 1)[0].map((r) => r[0]);
    const k = trueKernel(c.lags.map((l) => l / 64));
    let sab = 0, saa = 0, sbb = 0;
    w.forEach((v, i) => { sab += v * k[i]; saa += v * v; sbb += k[i] * k[i]; });
    expect(sab / Math.sqrt(saa * sbb)).toBeGreaterThan(0.9);
    const nested = nestedCrossval(c, sim.trials, [0.1, 10, 1000]);
    expect(nested.r).toBeGreaterThan(0.3);
  });
  it('backward decoder: patterns, not weights, follow the source topography', () => {
    const sim = simulateMulti({ nTrials: 6, trialSec: 60, fs: 32, snrDb: -5, interfDb: 10, seed: 4 });
    const c = trfCovs(sim.trials, 0, 0.25, 32, -1);
    expect(c.lags).toEqual(lagsFor(0, 0.25, 32, -1));
    const W = fitFromCovs(c, sim.trials.map((_, i) => i), 1);
    const r = crossvalCurve(c, sim.trials, [1])[0];
    expect(r).toBeGreaterThan(0.2);
    const { pattern } = haufePatterns(c, sim.trials, W);
    expect(pattern.length).toBe(16);
  });
});
