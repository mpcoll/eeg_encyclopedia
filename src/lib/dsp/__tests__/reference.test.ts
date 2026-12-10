import { describe, expect, it } from 'vitest';
import { applyData, averageMatrix, csdMatrix, eigSym, referenceMatrix, restMatrix } from '../reference';
import fx from './fixtures/reference_mne.json';

type V3 = [number, number, number];

function maxRelErr(a: ArrayLike<number>[], b: number[][]): number {
  let num = 0;
  let den = 0;
  for (let i = 0; i < b.length; i++)
    for (let t = 0; t < b[i].length; t++) {
      num = Math.max(num, Math.abs(a[i][t] - b[i][t]));
      den = Math.max(den, Math.abs(b[i][t]));
    }
  return num / den;
}

describe('re-referencing (preprocessing/referencing)', () => {
  it('a single-channel reference makes that channel zero and is reference-independent for differences', () => {
    const X = fx.data;
    const cz = fx.channels.indexOf('Cz');
    const Y = applyData(referenceMatrix(X.length, [cz]), X);
    for (const v of Y[cz]) expect(Math.abs(v)).toBeLessThan(1e-20);
    const a = fx.channels.indexOf('PO7');
    const b = fx.channels.indexOf('PO8');
    for (let t = 0; t < X[0].length; t++) expect(Y[a][t] - Y[b][t]).toBeCloseTo(X[a][t] - X[b][t], 18);
  });
  it('the average reference sums to zero across channels', () => {
    const Y = applyData(averageMatrix(fx.data.length), fx.data);
    for (let t = 0; t < Y[0].length; t++) expect(Math.abs(Y.reduce((s, r) => s + r[t], 0))).toBeLessThan(1e-18);
  });
  it('CSD matches mne.preprocessing.compute_current_source_density', () => {
    const M = csdMatrix(fx.u as V3[], { radius: fx.csd.radius });
    expect(maxRelErr(applyData(M, fx.data), fx.csd.out)).toBeLessThan(1e-8);
  });
  it('CSD does not depend on the reference of the input', () => {
    const M = csdMatrix(fx.u as V3[], { radius: fx.csd.radius });
    const ref = applyData(referenceMatrix(fx.data.length, [3]), fx.data);
    expect(maxRelErr(applyData(M, ref), fx.csd.out)).toBeLessThan(1e-8);
  });
  it('REST matches mne.set_eeg_reference("REST", forward=...)', () => {
    const M = restMatrix(fx.rest.G);
    expect(maxRelErr(applyData(M, fx.data), fx.rest.out)).toBeLessThan(1e-6);
  });
  it('Jacobi eigen-decomposition reconstructs a symmetric matrix', () => {
    const A = [
      [4, 1, 0.5],
      [1, 3, -0.2],
      [0.5, -0.2, 1],
    ];
    const { w, V } = eigSym(A);
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) {
        let s = 0;
        for (let k = 0; k < 3; k++) s += V[i][k] * w[k] * V[j][k];
        expect(s).toBeCloseTo(A[i][j], 10);
      }
  });
});
