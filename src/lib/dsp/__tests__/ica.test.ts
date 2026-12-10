import { describe, expect, it } from 'vitest';
import { correlation, eigSym, fastica, inv, kurtosis, matMul, pca, removeComponents, whiten, covariance } from '../ica';
import ref from './fixtures/ica_fastica.json';

// Reference values from data/scripts/make_ica_fixtures.py (scikit-learn FastICA, NumPy).
const { X: Xr, S_true, w_init, sklearn_sources, pca_variances } = ref as unknown as {
  X: number[][];
  S_true: number[][];
  w_init: number[][];
  sklearn_sources: number[][];
  pca_variances: number[];
};
const X = Xr.map((r) => Float64Array.from(r));

/** For each reference signal, the best |correlation| with any recovered signal. */
function bestMatch(ref: number[][], got: Float64Array[]): number[] {
  return ref.map((r) => Math.max(...got.map((g) => Math.abs(correlation(r, g)))));
}

describe('ICA toolkit', () => {
  it('PCA variances match NumPy', () => {
    const { variances } = pca(X);
    pca_variances.forEach((v, i) => expect(variances[i]).toBeCloseTo(v, 8));
  });

  it('whitening gives an identity covariance', () => {
    const { Z } = whiten(X);
    const C = covariance(Z);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) expect(C[i][j]).toBeCloseTo(i === j ? 1 : 0, 8);
  });

  it('eigSym and inv are consistent', () => {
    const S = [Float64Array.from([4, 1, 0.5]), Float64Array.from([1, 3, 0.2]), Float64Array.from([0.5, 0.2, 2])];
    const { values, vectors } = eigSym(S);
    for (let k = 0; k < 3; k++) {
      const v = vectors.map((r) => r[k]);
      const Sv = S.map((r) => r.reduce((s, x, j) => s + x * v[j], 0));
      Sv.forEach((x, i) => expect(x).toBeCloseTo(values[k] * v[i], 10));
    }
    const I = matMul(S, inv(S));
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) expect(I[i][j]).toBeCloseTo(i === j ? 1 : 0, 10);
  });

  it('FastICA recovers the same sources as scikit-learn (up to sign and order)', () => {
    const res = fastica(X, { wInit: w_init.map((r) => Float64Array.from(r)), tol: 1e-10, maxIter: 2000 });
    expect(res.converged).toBe(true);
    for (const r of bestMatch(sklearn_sources, res.sources)) expect(r).toBeGreaterThan(0.99999);
    for (const r of bestMatch(S_true, res.sources)) expect(r).toBeGreaterThan(0.98);
  });

  it('a seeded start converges to the same solution', () => {
    const res = fastica(X, { seed: 3, tol: 1e-10, maxIter: 2000 });
    for (const r of bestMatch(sklearn_sources, res.sources)) expect(r).toBeGreaterThan(0.9999);
  });

  it('mixing · sources reconstructs the data, and removing every component leaves only the mean', () => {
    const res = fastica(X, { seed: 1 });
    const back = matMul(res.mixing, res.sources);
    for (let c = 0; c < 3; c++) for (let t = 0; t < 50; t++) expect(back[c][t] + res.mean[c]).toBeCloseTo(X[c][t], 8);
    const empty = removeComponents(X, res.mixing, res.sources, [0, 1, 2]);
    for (let c = 0; c < 3; c++) for (let t = 0; t < 50; t++) expect(empty[c][t]).toBeCloseTo(res.mean[c], 8);
  });

  it('kurtosis is large for sparse signals and negative for a sinusoid', () => {
    expect(kurtosis(S_true[0])).toBeGreaterThan(5);
    expect(kurtosis(S_true[2])).toBeCloseTo(-1.5, 1);
  });
});
