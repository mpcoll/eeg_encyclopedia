import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { cholesky, eigSym, matmul, pinvSym, svdWide, transpose } from '../linalg';
import { ctf, makeLcmv, makeMinNorm, makeWhitener, peakLocalizationError, psf, spatialDispersion, type GainMatrix } from '../inverse';
import { decodeLeadfield, pickMontage, pickSources } from '../../data/sourceModel';

const root = resolve(__dirname, '../../../..');
const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/inverse_mne.json'), 'utf8'));

function loadFixed() {
  const meta = JSON.parse(readFileSync(resolve(root, 'public/data/src_lf_fixed.json'), 'utf8'));
  const b = readFileSync(resolve(root, 'public/data/src_lf_fixed.bin'));
  return decodeLeadfield(meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
}

const flat = (m: number[][]) => Float64Array.from(m.flat());

/** max |a − b| / max |b| */
function relErr(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let num = 0;
  let den = 0;
  for (let i = 0; i < b.length; i++) {
    num = Math.max(num, Math.abs(a[i] - b[i]));
    den = Math.max(den, Math.abs(b[i]));
  }
  return num / den;
}

describe('linalg', () => {
  it('eigSym reconstructs a symmetric matrix', () => {
    const n = 7;
    const A = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) A[i * n + j] = A[j * n + i] = Math.sin(i * 3 + j * 1.7) + (i === j ? 3 : 0);
    const { values, vectors } = eigSym(A, n);
    for (let k = 1; k < n; k++) expect(values[k]).toBeLessThanOrEqual(values[k - 1]);
    const VL = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) VL[i * n + k] = vectors[i * n + k] * values[k];
    const rec = matmul(VL, transpose(vectors, n, n), n, n, n);
    expect(relErr(rec, A)).toBeLessThan(1e-12);
  });
  it('cholesky, pinvSym and svdWide agree with their definitions', () => {
    const A = Float64Array.from([4, 2, 0.6, 2, 5, 1, 0.6, 1, 3]);
    const L = cholesky(A, 3);
    expect(relErr(matmul(L, transpose(L, 3, 3), 3, 3, 3), A)).toBeLessThan(1e-14);
    const I = matmul(pinvSym(A, 3), A, 3, 3, 3);
    expect(relErr(I, [1, 0, 0, 0, 1, 0, 0, 0, 1])).toBeLessThan(1e-12);
    const B = Float64Array.from({ length: 3 * 8 }, (_, i) => Math.cos(i * 1.3) + (i % 5));
    const { U, s, V, r } = svdWide(B, 3, 8);
    const US = new Float64Array(3 * r);
    for (let i = 0; i < 3; i++) for (let k = 0; k < r; k++) US[i * r + k] = U[i * r + k] * s[k];
    expect(relErr(matmul(US, transpose(V, 8, r), 3, r, 8), B)).toBeLessThan(1e-10);
  });
});

describe('inverse solutions match MNE-Python 1.13', () => {
  const lf = loadFixed();
  // The fixture uses the ERP CORE montage at the ico-3 sources, average-referenced.
  const sub = pickSources(pickMontage(lf, fx.channels), fx.ico3_indices);
  const gain: GainMatrix = { G: sub.G, nChan: sub.nChan, nSrc: sub.nSrc };
  const C = flat(fx.noise_cov);
  const x = Float64Array.from(fx.data);
  const lambda2 = fx.lambda2;

  it('whitener has the expected rank and whitens the covariance', () => {
    const wh = makeWhitener(C, gain.nChan);
    expect(wh.rank).toBe(gain.nChan - 1);
    const WC = matmul(wh.W, C, wh.rank, gain.nChan, gain.nChan);
    const WCWt = matmul(WC, transpose(wh.W, wh.rank, gain.nChan), wh.rank, gain.nChan, wh.rank);
    for (let i = 0; i < wh.rank; i++) for (let j = 0; j < wh.rank; j++) expect(WCWt[i * wh.rank + j]).toBeCloseTo(i === j ? 1 : 0, 8);
  });

  for (const [key, method, depth] of [
    ['MNE_nodepth', 'MNE', null],
    ['dSPM_nodepth', 'dSPM', null],
    ['sLORETA_nodepth', 'sLORETA', null],
    ['MNE_depth', 'MNE', 0.8],
    ['dSPM_depth', 'dSPM', 0.8],
    ['sLORETA_depth', 'sLORETA', 0.8],
    ['eLORETA_nodepth', 'eLORETA', null],
  ] as const) {
    it(`${method} (${depth ? 'depth 0.8' : 'no depth'})`, () => {
      const inv = makeMinNorm(gain, C, method, { lambda2, depth, eps: 1e-8, maxIter: 200 });
      expect(relErr(inv.apply(x), fx[key])).toBeLessThan(1e-4);
    });
  }

  for (const [key, wn] of [
    ['LCMV_unit-noise-gain', 'unit-noise-gain'],
    ['LCMV_unit-gain', 'unit-gain'],
  ] as const) {
    it(`LCMV ${wn}`, () => {
      const bf = makeLcmv(gain, flat(fx.data_cov), C, { reg: 0.05, weightNorm: wn });
      expect(relErr(bf.apply(x), fx[key])).toBeLessThan(1e-4);
    });
  }

  it('resolution matrix column (PSF) and row (CTF)', () => {
    const inv = makeMinNorm(gain, C, 'MNE', { lambda2, depth: 0.8 });
    expect(relErr(psf(inv, gain, fx.src_true), fx.resolution_MNE_depth_col_true)).toBeLessThan(1e-4);
    expect(relErr(ctf(inv, gain, fx.src_true), fx.resolution_MNE_depth_row_true)).toBeLessThan(1e-4);
  });

  it('peak localization error and spatial dispersion', () => {
    const pos = Float64Array.from([0, 0, 0, 0.01, 0, 0, 0, 0.02, 0]);
    expect(peakLocalizationError([0.1, -1, 0.2], 0, pos)).toBeCloseTo(0.01, 12);
    expect(spatialDispersion([1, 0, 0], 0, pos)).toBe(0);
    expect(spatialDispersion([1, 1, 0], 0, pos)).toBeCloseTo(Math.sqrt(0.0001 / 2), 12);
  });
});
