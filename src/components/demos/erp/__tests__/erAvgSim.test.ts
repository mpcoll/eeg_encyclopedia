import { describe, expect, it } from 'vitest';
import { argExtreme, erpWaveform, fwhm, mean, noiseTrials, plusMinus, rms, rmsDiff, times } from '../erAvgSim';

const T = times(250, -0.2, 0.8);

describe('erp-averaging simulation', () => {
  it('the ± average cancels a time-locked signal exactly', () => {
    const s = erpWaveform(T, [{ latency: 0.35, amplitude: 8, sd: 0.05 }]);
    const trials = Array.from({ length: 10 }, () => s);
    expect(rms(plusMinus(trials))).toBeLessThan(1e-12);
  });

  it('residual noise falls as 1/sqrt(N) on average', () => {
    const noise = noiseTrials(400, T.length, 10, 3);
    const zero = new Float64Array(T.length);
    const r16 = rmsDiff(mean(noise, 16), zero);
    const r256 = rmsDiff(mean(noise, 256), zero);
    // 16x more trials: 4x less noise (loose bounds for one random draw)
    expect(r16 / r256).toBeGreaterThan(3);
    expect(r16 / r256).toBeLessThan(5.5);
  });

  it('Gaussian jitter widens and lowers a Gaussian component as predicted', () => {
    const sd = 0.05;
    const j = 0.04;
    // Average over a fine, symmetric grid of shifts weighted by the jitter density
    const shifts = Array.from({ length: 401 }, (_, k) => (k - 200) * 0.001);
    const w = shifts.map((x) => Math.exp(-(x * x) / (2 * j * j)));
    const wsum = w.reduce((a, b) => a + b, 0);
    const avg = new Float64Array(T.length);
    shifts.forEach((x, k) => {
      const c = erpWaveform(T, [{ latency: 0.35, amplitude: 8, sd }], x);
      for (let i = 0; i < T.length; i++) avg[i] += (w[k] / wsum) * c[i];
    });
    const p = argExtreme(avg, 0, T.length);
    const total = Math.sqrt(sd * sd + j * j);
    expect(avg[p]).toBeCloseTo((8 * sd) / total, 2);
    expect(fwhm(avg, p, 1 / 250)).toBeCloseTo(2.3548 * total, 2);
  });
});
