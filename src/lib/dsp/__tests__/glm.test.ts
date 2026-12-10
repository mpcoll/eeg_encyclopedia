import { describe, expect, it } from 'vitest';
import {
  contrast,
  epochAverage,
  expandedPrediction,
  factorColumns,
  ols,
  rejectSegments,
  row,
  secondLevel,
  timeExpandedFit,
  toMatrix,
  vif,
  type ExpandedPredictor,
} from '../glm';
import fx from './fixtures/glm_mne.json';

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}
function maxAbs(a: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]));
  return m;
}

describe('ols matches mne.stats.linear_regression', () => {
  const { X, Y, n, p, m, beta, stderr, t } = fx.ols;
  const fit = ols(X.flat(), n, p, Y.flat(), m);
  it('beta, stderr and t for every predictor', () => {
    for (let j = 0; j < p; j++) {
      expect(maxAbsDiff(row(fit.beta, j, m), beta[j])).toBeLessThan(1e-8 * Math.max(1, maxAbs(beta[j])));
      expect(maxAbsDiff(row(fit.stderr, j, m), stderr[j])).toBeLessThan(1e-8);
      expect(maxAbsDiff(row(fit.t, j, m), t[j])).toBeLessThan(1e-6 * Math.max(1, maxAbs(t[j])));
    }
  });
  it('a contrast on one coefficient equals that coefficient', () => {
    const c = contrast(fit, [0, 1, 0]);
    expect(maxAbsDiff(c.est, row(fit.beta, 1, m))).toBeLessThan(1e-12);
    expect(maxAbsDiff(c.t, row(fit.t, 1, m))).toBeLessThan(1e-9);
  });
});

describe('coding schemes', () => {
  const levels = ['a', 'b', 'a', 'a', 'b', 'b', 'b'];
  const y = [1, 5, 2, 3, 4, 6, 6]; // means: a = 2, b = 5.25
  const fitWith = (coding: 'dummy' | 'treatment' | 'effect') => {
    const { X, n, p } = toMatrix(factorColumns(levels, ['a', 'b'], coding));
    return ols(X, n, p, y, 1).beta;
  };
  it('dummy coding gives the cell means (regression = averaging)', () => {
    const b = fitWith('dummy');
    expect(b[0]).toBeCloseTo(2, 12);
    expect(b[1]).toBeCloseTo(5.25, 12);
  });
  it('treatment coding gives the reference mean and the difference', () => {
    const b = fitWith('treatment');
    expect(b[0]).toBeCloseTo(2, 12);
    expect(b[1]).toBeCloseTo(3.25, 12);
  });
  it('effect coding gives the mean of the cell means and half the difference', () => {
    const b = fitWith('effect');
    expect(b[0]).toBeCloseTo((2 + 5.25) / 2, 12);
    expect(b[1]).toBeCloseTo((2 - 5.25) / 2, 12);
  });
  it('collinear designs are reported, and VIF grows with correlation', () => {
    const x1 = [1, 2, 3, 4, 5, 6];
    const cols = [
      { name: 'i', values: new Float64Array(6).fill(1) },
      { name: 'x1', values: Float64Array.from(x1) },
      { name: 'x2', values: Float64Array.from(x1, (v) => 2 * v) },
    ];
    const { X, n, p } = toMatrix(cols);
    expect(() => ols(X, n, p, [1, 2, 3, 4, 5, 7], 1)).toThrow();
    const v = vif(Float64Array.from([1, 1, 0, 1, 2, 2.1, 1, 3, 2.9, 1, 4, 4.2]), 4, 3);
    expect(Number.isNaN(v[0])).toBe(true); // the intercept has no VIF
    const a = [1, 2, 3, 4];
    const b = [0, 2.1, 2.9, 4.2];
    const ma = 2.5;
    const mb = (0 + 2.1 + 2.9 + 4.2) / 4;
    const sab = a.reduce((s, x, i) => s + (x - ma) * (b[i] - mb), 0);
    const saa = a.reduce((s, x) => s + (x - ma) ** 2, 0);
    const sbb = b.reduce((s, x) => s + (x - mb) ** 2, 0);
    const r2 = (sab * sab) / (saa * sbb);
    expect(v[1]).toBeCloseTo(1 / (1 - r2), 9); // two predictors: VIF = 1 / (1 − r²)
    expect(v[2]).toBeCloseTo(1 / (1 - r2), 9);
  });
  it('second level: one-sample t across participants', () => {
    const s = secondLevel([[1, 2], [3, 2], [2, 2.6]]);
    expect(s.mean[0]).toBeCloseTo(2, 12);
    expect(s.t[0]).toBeCloseTo(2 / (1 / Math.sqrt(3)), 10);
    expect(s.df).toBe(2);
  });
});

describe('time-expanded regression matches mne.stats.linear_regression_raw', () => {
  const R = fx.rerp;
  const sf = R.sfreq;
  const ev = R.events as number[][];
  const build = (): ExpandedPredictor[] => {
    const on = (code: number) => ev.filter((e) => e[2] === code).map((e) => e[0]);
    const tm = R.tmin as Record<string, number>;
    const tx = R.tmax as Record<string, number>;
    return [
      { name: 'a', onsets: on(1), tmin: tm.a, tmax: tx.a },
      { name: 'b', onsets: on(2), tmin: tm.b, tmax: tx.b },
      { name: 'resp', onsets: on(3), tmin: tm.resp, tmax: tx.resp },
      { name: 'rtslope', onsets: ev.map((e) => e[0]), values: R.rtcov, tmin: tm.rtslope, tmax: tx.rtslope },
    ];
  };
  const keys = ['a', 'b', 'resp', 'rtslope'] as const;
  it('without rejection', () => {
    const fit = timeExpandedFit(R.data, sf, build());
    expect(fit.singular).toBe(false);
    keys.forEach((k, q) => {
      expect(fit.times[q][0]).toBeCloseTo((R.plain_tmin as Record<string, number>)[k], 12);
      for (let c = 0; c < 2; c++) {
        const ref = (R.plain as Record<string, number[][]>)[k][c];
        expect(fit.betas[q][c].length).toBe(ref.length);
        expect(maxAbsDiff(fit.betas[q][c], ref)).toBeLessThan(1e-7);
      }
    });
  });
  it('with MNE’s peak-to-peak segment rejection', () => {
    const mask = rejectSegments(
      R.data.map((d) => ({ data: d, threshold: R.reject_eeg_uv })),
      sf,
      R.tstep,
    );
    expect(mask.reduce((s, v) => s + v, 0)).toBeGreaterThan(0);
    const fit = timeExpandedFit(R.data, sf, build(), { reject: mask });
    keys.forEach((k, q) => {
      for (let c = 0; c < 2; c++) expect(maxAbsDiff(fit.betas[q][c], (R.reject as Record<string, number[][]>)[k][c])).toBeLessThan(1e-7);
    });
  });
  it('recovers known responses from overlapping events, where averaging does not', () => {
    const sfr = 100;
    const n = 6000;
    const kern = Float64Array.from({ length: 81 }, (_, k) => Math.sin((Math.PI * k) / 80) * (k < 40 ? 1 : -0.5));
    let s = 30;
    const onsets: number[] = [];
    let seed = 1;
    const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    while (s < n - 100) {
      onsets.push(s);
      s += 30 + Math.floor(rand() * 40); // SOA 300-700 ms: responses overlap
    }
    const y = new Float64Array(n);
    for (const o of onsets) for (let k = 0; k < 81; k++) y[o + k] += kern[k];
    const pr: ExpandedPredictor[] = [{ name: 'stim', onsets, tmin: 0, tmax: 0.8 }];
    const fit = timeExpandedFit([y], sfr, pr);
    expect(maxAbsDiff(fit.betas[0][0], kern)).toBeLessThan(1e-9);
    const avg = epochAverage(y, onsets, sfr, 0, 0.8);
    expect(maxAbsDiff(avg.mean, kern)).toBeGreaterThan(0.2);
    const pred = expandedPrediction(n, pr, fit);
    expect(maxAbsDiff(pred, y)).toBeLessThan(1e-9);
  });
  it('a constant stimulus-response interval is not identifiable without a ridge', () => {
    const onsets = Array.from({ length: 50 }, (_, i) => 20 + i * 70 + (i % 3) * 7);
    const y = new Float64Array(3700).map((_, i) => Math.sin(i / 7));
    const pr: ExpandedPredictor[] = [
      { name: 'stim', onsets, tmin: 0, tmax: 0.8 },
      { name: 'resp', onsets: onsets.map((o) => o + 40), tmin: -0.3, tmax: 0.3 },
    ];
    expect(timeExpandedFit([y], 100, pr).singular).toBe(true);
    expect(timeExpandedFit([y], 100, pr, { ridge: 1 }).singular).toBe(false);
  });
  it('a fixed SOA shorter than the window is barely identifiable (edges only)', () => {
    const fixed = Array.from({ length: 50 }, (_, i) => 20 + i * 40);
    const jit = fixed.map((o, i) => o + ((i * 7) % 13) - 6);
    const y = new Float64Array(2100).map((_, i) => Math.sin(i / 7));
    const a = timeExpandedFit([y], 100, [{ name: 's', onsets: fixed, tmin: 0, tmax: 0.8 }], { diagnostics: true });
    const b = timeExpandedFit([y], 100, [{ name: 's', onsets: jit, tmin: 0, tmax: 0.8 }], { diagnostics: true });
    const far = timeExpandedFit([y], 100, [{ name: 's', onsets: fixed.filter((_, i) => i % 3 === 0), tmin: 0, tmax: 0.8 }], { diagnostics: true });
    expect(far.varianceInflation![0]).toBeCloseTo(1, 9); // no overlap: same as averaging
    expect(b.varianceInflation![0]).toBeGreaterThan(1);
    expect(a.varianceInflation![0]).toBeGreaterThan(4 * b.varianceInflation![0]);
  });
});
