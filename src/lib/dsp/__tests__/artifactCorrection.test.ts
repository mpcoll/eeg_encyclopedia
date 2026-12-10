import { describe, expect, it } from 'vitest';
import fx from './fixtures/artifact_correction.json';
import {
  asrCalibrate,
  asrProcess,
  corr,
  eogRegressionApply,
  eogRegressionFit,
  fastica,
  icaSources,
  peakToPeak,
  sqrtmSym,
  stepMax,
  symEig,
} from '../artifactCorrection';
import { rng as mulberry32 } from '../random';

const rows = (m: number[][]) => m.map((r) => Float64Array.from(r));

describe('rejection criteria', () => {
  it('step function and peak-to-peak match the Python definitions', () => {
    const [veog, heog] = fx.eog;
    const vals = [stepMax(veog, fx.step.win, fx.step.step), stepMax(heog, fx.step.win, fx.step.step), stepMax(fx.eeg[3], fx.step.win, fx.step.step)];
    vals.forEach((v, i) => expect(v).toBeCloseTo(fx.step.values[i], 4));
    expect(peakToPeak(veog)).toBeCloseTo(fx.step.ptp[0], 4);
    expect(peakToPeak(heog)).toBeCloseTo(fx.step.ptp[1], 4);
  });
});

describe('EOG regression', () => {
  it('matches MNE EOGRegression on continuous data', () => {
    const eeg = rows(fx.eeg);
    const eog = rows(fx.eog);
    const coef = eogRegressionFit([{ eeg, eog }]);
    coef.forEach((r, i) => r.forEach((b, j) => expect(b).toBeCloseTo(fx.coef_raw[i][j], 5)));
    const clean = eogRegressionApply(coef, eeg, eog);
    fx.clean_raw_first100.forEach((r, i) => r.forEach((v, t) => expect(clean[i][t]).toBeCloseTo(v, 3)));
  });

  it('matches MNE EOGRegression on epochs (demeaned per epoch)', () => {
    const segs = fx.epoch_starts.map((s) => ({
      eeg: fx.eeg.map((r) => Float64Array.from(r.slice(s, s + fx.epoch_len))),
      eog: fx.eog.map((r) => Float64Array.from(r.slice(s, s + fx.epoch_len))),
    }));
    const coef = eogRegressionFit(segs);
    coef.forEach((r, i) => r.forEach((b, j) => expect(b).toBeCloseTo(fx.coef_epochs[i][j], 5)));
  });
});

describe('linear algebra', () => {
  it('symmetric eigenvalues and matrix square root', () => {
    const { values, vectors } = symEig(fx.sym.A);
    values.forEach((v, i) => expect(v).toBeCloseTo(fx.sym.values[i], 8));
    // A v = λ v
    for (let k = 0; k < values.length; k++)
      for (let i = 0; i < values.length; i++) {
        const av = fx.sym.A[i].reduce((s, a, j) => s + a * vectors[j][k], 0);
        expect(av).toBeCloseTo(values[k] * vectors[i][k], 8);
      }
    const S = sqrtmSym(fx.sym.A);
    S.forEach((r, i) => r.forEach((v, j) => expect(v).toBeCloseTo(fx.sym.sqrtm[i][j], 8)));
  });
});

describe('simplified ASR', () => {
  it('matches the NumPy reference of the same algorithm', () => {
    const state = asrCalibrate(rows(fx.asr.calib), fx.sfreq, fx.asr.cutoff);
    const res = asrProcess(rows(fx.asr.X), fx.sfreq, state);
    expect(res.removed).toEqual(fx.asr.removed);
    for (const [i, col] of Object.entries(fx.asr.Y_samples)) col.forEach((v, c) => expect(res.Y[c][Number(i)]).toBeCloseTo(v, 6));
  });
});

describe('FastICA', () => {
  it('recovers independent non-Gaussian sources from a mixture', () => {
    const rand = mulberry32(3);
    const n = 4000;
    const s1 = Float64Array.from({ length: n }, (_, t) => Math.sign(Math.sin(t / 37)));
    const s2 = Float64Array.from({ length: n }, () => rand() * 2 - 1);
    const s3 = Float64Array.from({ length: n }, (_, t) => ((t % 91) / 45.5) - 1);
    const A = [
      [1, 0.5, 0.3],
      [0.4, 1, 0.6],
      [0.2, 0.7, 1],
    ];
    const S = [s1, s2, s3];
    const X = A.map((row) => Float64Array.from({ length: n }, (_, t) => row.reduce((s, a, j) => s + a * S[j][t], 0)));
    const ica = fastica(X, mulberry32(1));
    const est = icaSources(ica, X);
    for (const s of S) expect(Math.max(...est.map((e) => Math.abs(corr(e, s))))).toBeGreaterThan(0.99);
  });
});
