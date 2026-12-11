import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  compareRdms,
  correlationRdm,
  crossValidatedRdm,
  euclideanRdm,
  kendallTauA,
  noiseCeiling,
  pairIndex,
  rankdata,
  whiten,
  whitener,
} from '../rsa';
import { decodeRsaN170 } from '../../data/rsaN170';
import { MODELS, allRdms, ceilings, modelFits } from '../../../components/demos/mvpa/rsaReal';

const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/rsa_rsatoolbox.json'), 'utf8'));
const close = (a: ArrayLike<number>, b: ArrayLike<number>, tol = 1e-9) => {
  expect(a.length).toBe(b.length);
  for (let i = 0; i < a.length; i++) expect(Math.abs(a[i] - b[i])).toBeLessThan(tol);
};

describe('rsa distances match rsatoolbox', () => {
  const folds: number[][][] = fx.folds;
  const K: number = fx.K;
  const C: number = fx.C;
  const mean = Array.from({ length: K }, (_, k) => Array.from({ length: C }, (_, c) => folds.reduce((s, f) => s + f[k][c], 0) / folds.length));
  const W = whitener(fx.cov.flat(), C);
  it('correlation distance', () => close(correlationRdm(mean), fx.correlation));
  it('squared Euclidean per channel', () => close(euclideanRdm(mean), fx.euclidean));
  it('Mahalanobis = Euclidean on whitened patterns', () => close(euclideanRdm(whiten(mean, W, C)), fx.mahalanobis, 1e-8));
  it('crossnobis = cross-validated Euclidean on whitened folds', () => close(crossValidatedRdm(folds.map((f) => whiten(f, W, C))), fx.crossnobis, 1e-8));
  it('pair index follows the condensed order', () => {
    expect(pairIndex(0, 1, 5)).toBe(0);
    expect(pairIndex(0, 4, 5)).toBe(3);
    expect(pairIndex(1, 2, 5)).toBe(4);
    expect(pairIndex(3, 4, 5)).toBe(9);
    expect(pairIndex(4, 3, 5)).toBe(9);
  });
});

describe('rsa comparisons and noise ceiling match rsatoolbox', () => {
  const rdms: number[][] = fx.rdms;
  for (const m of ['pearson', 'spearman', 'tau-a'] as const) {
    it(`compare (${m})`, () =>
      close(
        rdms.map((r) => compareRdms(fx.model, r, m)),
        fx[`compare_${m}`],
        1e-9,
      ));
    it(`noise ceiling (${m})`, () => {
      const nc = noiseCeiling(rdms, m);
      close([nc.lower, nc.upper], fx[`ceiling_${m}`], 1e-9);
    });
  }
  it('ranks ties by their average', () => close(rankdata([3, 1, 3, 2]), [3.5, 1, 3.5, 2]));
  it('tau-a counts ties as neither concordant nor discordant', () => {
    expect(kendallTauA([1, 2, 3], [1, 1, 2])).toBeCloseTo(2 / 3, 12);
  });
});

describe('N170 demo RDMs (rsaReal.ts) match rsatoolbox on the shipped data', () => {
  const rd = (n: string) => {
    const b = readFileSync(resolve(__dirname, '../../../../public/data/' + n));
    return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
  };
  const meta = JSON.parse(readFileSync(resolve(__dirname, '../../../../public/data/rsa_n170.json'), 'utf8'));
  const d = decodeRsaN170(meta, rd('rsa_n170.bin'));
  const t: number = fx.n170.t_index;
  for (const dist of ['correlation', 'euclidean', 'mahalanobis', 'crossnobis'] as const) {
    it(`${dist} RDMs of all participants at 148 ms`, () => {
      const r = allRdms(d, dist);
      // the shipped patterns are stored as int16, so float32 covariances limit the agreement
      r.forEach((perT, s) => close(perT[t], fx.n170.rdms[dist][s], 1e-5));
    });
  }
  for (const m of ['pearson', 'spearman', 'tau-a'] as const) {
    it(`crossnobis model fits and noise ceiling (${m})`, () => {
      const r = allRdms(d, 'crossnobis');
      const f = modelFits(r, m);
      MODELS.forEach((_, i) => close(f[i][t], fx.n170.fits[m][i], 1e-6));
      const c = ceilings(r, m)[t];
      close([c.lower, c.upper], fx.n170.ceiling[m], 1e-6);
    });
  }
});
