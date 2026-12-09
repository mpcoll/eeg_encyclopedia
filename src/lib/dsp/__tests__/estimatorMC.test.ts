import { describe, expect, it } from 'vitest';
import { atFreq, biasDb, cachedTapers, interpDb, medianRelSD, runEstimator, summarize } from '../estimatorMC';
import { gaussian, rng } from '../random';

const SF = 128;
const white = (R: number, n: number, seed: number) => {
  const randn = gaussian(rng(seed));
  return Array.from({ length: R }, () => Float64Array.from({ length: n }, randn));
};
const truth = () => 2 / SF; // one-sided density of unit-variance white noise

describe('Monte-Carlo evaluation of spectral estimators (white noise)', () => {
  const xs = white(200, 512, 11);

  it('periodogram: unbiased, relative SD ≈ 1', () => {
    for (const window of ['boxcar', 'hann'] as const) {
      const run = runEstimator(xs, SF, { kind: 'periodogram', window });
      const s = summarize(run, truth);
      expect(run.k).toBe(1);
      expect(Math.abs(biasDb(s, run, 5, 55).db)).toBeLessThan(0.15);
      expect(medianRelSD(s, 2, 55)).toBeGreaterThan(0.9);
      expect(medianRelSD(s, 2, 55)).toBeLessThan(1.1);
    }
  });

  it('Welch: relative SD ≈ 1/√K (mean) and ≈ 1.4/√K (median)', () => {
    const run = runEstimator(xs, SF, { kind: 'welch', segSec: 0.5, overlap: 0.5, window: 'hann', average: 'mean' });
    expect(run.k).toBe(15); // (512 − 64) / 32 + 1
    const s = summarize(run, truth);
    expect(medianRelSD(s, 2, 55) * Math.sqrt(run.k)).toBeGreaterThan(0.95);
    expect(medianRelSD(s, 2, 55) * Math.sqrt(run.k)).toBeLessThan(1.15);
    expect(run.enbwHz).toBeCloseTo(1.5 / 0.5, 6);
    const med = runEstimator(xs, SF, { kind: 'welch', segSec: 0.25, overlap: 0, window: 'hann', average: 'median' });
    const sm = summarize(med, truth);
    expect(med.k).toBe(16);
    expect(Math.abs(biasDb(sm, med, 5, 55).db)).toBeLessThan(0.3); // bias-corrected median
    const ratio = medianRelSD(sm, 2, 55) * Math.sqrt(med.k);
    expect(ratio).toBeGreaterThan(1.2);
    expect(ratio).toBeLessThan(1.6);
  });

  it('multitaper: relative SD ≈ 1/√K, ENBW ≈ bandwidth', () => {
    for (const adaptive of [false, true]) {
      const run = runEstimator(xs, SF, { kind: 'multitaper', bandwidth: 2, adaptive });
      const s = summarize(run, truth);
      expect(run.k).toBe(7);
      expect(Math.abs(biasDb(s, run, 5, 55).db)).toBeLessThan(0.15);
      expect(medianRelSD(s, 2, 55) * Math.sqrt(run.k)).toBeGreaterThan(0.9);
      expect(medianRelSD(s, 2, 55) * Math.sqrt(run.k)).toBeLessThan(1.15);
      expect(run.enbwHz).toBeGreaterThan(1.6);
      expect(run.enbwHz).toBeLessThan(2.1);
    }
    expect(cachedTapers(512, SF, 2)).toBe(cachedTapers(512, SF, 2));
  });
});

describe('helpers', () => {
  it('interpolates in dB and reads values at a frequency', () => {
    const f = Float64Array.from([0, 1, 2, 3]);
    const p = Float64Array.from([1, 10, 100, 1000]);
    expect(interpDb(f, p, [1, 1.5, 3, 4])).toEqual([10, 15, 30, NaN]);
    expect(atFreq(f, p, 2.2)).toBe(100);
  });
});
