import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { avgRefBasis, estimateCov, kfoldBounds, stackEpochs, whiteningCheck } from '../noiseCov';
import { decodeBaseline, decodeNoiseCov, grandAverageNoiseCov, type N170BaselineMeta, type N170NoiseCovMeta } from '../../data/erpcoreSource';

const root = resolve(__dirname, '../../../..');
const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/noisecov_mne.json'), 'utf8'));

function buf(name: string): ArrayBuffer {
  const b = readFileSync(resolve(root, 'public/data', name));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}
const baseline = decodeBaseline(JSON.parse(readFileSync(resolve(root, 'public/data/erpcore_n170_baseline.json'), 'utf8')) as N170BaselineMeta, buf('erpcore_n170_baseline.bin'));

function relErr(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let num = 0;
  let den = 0;
  for (let i = 0; i < b.length; i++) {
    num = Math.max(num, Math.abs(a[i] - b[i]));
    den = Math.max(den, Math.abs(b[i]));
  }
  return num / den;
}

describe('noise covariance (MNE compute_covariance)', () => {
  it('Helmert basis is orthonormal and orthogonal to the constant vector', () => {
    const p = 6;
    const B = avgRefBasis(p);
    for (let a = 0; a < p - 1; a++) {
      let s1 = 0;
      for (let i = 0; i < p; i++) s1 += B[i * (p - 1) + a];
      expect(Math.abs(s1)).toBeLessThan(1e-12);
      for (let b = 0; b < p - 1; b++) {
        let s = 0;
        for (let i = 0; i < p; i++) s += B[i * (p - 1) + a] * B[i * (p - 1) + b];
        expect(s).toBeCloseTo(a === b ? 1 : 0, 12);
      }
    }
  });

  it('k-fold bounds follow scikit-learn', () => {
    expect(kfoldBounds(10, 3)).toEqual([
      [0, 4],
      [4, 7],
      [7, 10],
    ]);
  });

  for (const key of ['first4', 'all'] as const) {
    const n = fx[`${key}_n_epochs`] as number;
    const { X, n: ns, p } = stackEpochs(baseline.epochs.slice(0, n));
    for (const method of ['empirical', 'ledoit_wolf', 'shrunk'] as const) {
      it(`${method}, ${n} epochs, matches MNE`, () => {
        const est = estimateCov(X, ns, p, method);
        expect(relErr(est.C, (fx[`${key}_${method}`] as number[][]).flat())).toBeLessThan(2e-4);
        if (method !== 'empirical') expect(est.shrinkage!).toBeCloseTo(fx[`${key}_${method}_shrinkage`], 3);
      });
    }
  }

  it('whitening check: the full-data covariance whitens held-out epochs to about unit variance', () => {
    const ne = baseline.epochs.length;
    const train = stackEpochs(baseline.epochs, Array.from({ length: ne }, (_, i) => i).filter((i) => i % 2 === 0));
    const test = stackEpochs(baseline.epochs, Array.from({ length: ne }, (_, i) => i).filter((i) => i % 2 === 1));
    const good = estimateCov(train.X, train.n, train.p, 'shrunk');
    const chk = whiteningCheck(good.C, train.p, test.X, test.n);
    const mean = chk.variance.reduce((a, b) => a + b, 0) / chk.variance.length;
    expect(mean).toBeGreaterThan(0.8);
    expect(mean).toBeLessThan(1.6);
    // 2 epochs (104 samples) of empirical covariance: the weakest directions are badly under-estimated
    const few = stackEpochs(baseline.epochs, [0, 2]);
    const bad = estimateCov(few.X, few.n, few.p, 'empirical');
    const chkBad = whiteningCheck(bad.C, few.p, test.X, test.n);
    expect(Math.max(...chkBad.variance)).toBeGreaterThan(5);
    expect(chkBad.loglik).toBeLessThan(chk.loglik);
  });

  it('grand-average noise covariance scales as 1/(S² n)', () => {
    const meta = JSON.parse(readFileSync(resolve(root, 'public/data/erpcore_n170_noisecov.json'), 'utf8')) as N170NoiseCovMeta;
    const nc = decodeNoiseCov(meta, buf('erpcore_n170_noisecov.bin'));
    const ga = grandAverageNoiseCov(nc, 'faces', [0]);
    const p = meta.channels.length;
    expect(ga[0]).toBeCloseTo(nc.covs[0][0] / meta.n_trials[0][0], 9);
    const d = grandAverageNoiseCov(nc, 'diff');
    expect(d[p + 1]).toBeGreaterThan(grandAverageNoiseCov(nc, 'faces')[p + 1]);
  });
});
