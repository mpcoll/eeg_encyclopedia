import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeLeadfield, pickMontage, pickSources, loadSourceMesh } from '../../data/sourceModel';
import { parseEegbciCsd, type EegbciCsdMeta } from '../../data/eegbciCsd';
import { dicsContrast, makeDics, twoSourceCov } from '../beamformer';
import { filterPower } from '../inverse';
import { gammaMap, mxne } from '../sparse';

const root = resolve(__dirname, '../../../..');
const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/beamformer_mne.json'), 'utf8'));

function loadFixed() {
  const meta = JSON.parse(readFileSync(resolve(root, 'public/data/src_lf_fixed.json'), 'utf8'));
  const b = readFileSync(resolve(root, 'public/data/src_lf_fixed.bin'));
  return decodeLeadfield(meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
}
function loadIco3(): Int32Array {
  const meta = JSON.parse(readFileSync(resolve(root, 'public/data/src_mesh.json'), 'utf8'));
  const b = readFileSync(resolve(root, 'public/data/src_mesh.bin'));
  const spec = meta.blocks.ico3;
  return new Int32Array(b.buffer.slice(b.byteOffset + spec.offset, b.byteOffset + spec.offset + spec.shape[0] * 4));
}
function loadCsd() {
  const meta: EegbciCsdMeta = JSON.parse(readFileSync(resolve(root, 'public/data/bf_eegbci_csd.json'), 'utf8'));
  const b = readFileSync(resolve(root, 'public/data/bf_eegbci_csd.bin'));
  return parseEegbciCsd(meta, new Int16Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)));
}

function relErr(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let num = 0;
  let den = 0;
  for (let i = 0; i < b.length; i++) {
    num = Math.max(num, Math.abs(a[i] - b[i]));
    den = Math.max(den, Math.abs(b[i]));
  }
  return num / den;
}

void loadSourceMesh; // (browser loader; tests decode the files directly)

describe('DICS', () => {
  const lf = loadFixed();
  const ico3 = loadIco3();
  const csd = loadCsd();
  const g = pickSources(pickMontage(lf, csd.meta.channels), ico3);
  const gain = { G: g.G, nChan: g.nChan, nSrc: g.nSrc };
  const Ca = csd.get(1, 'execution', 'right', 'alpha');
  const Cr = csd.get(1, 'execution', 'rest', 'alpha');

  it('matches mne.beamformer.make_dics + apply_dics_csd (common filter, unit-noise-gain)', () => {
    const { pActive, pBase } = dicsContrast(gain, Ca, Cr, { reg: 0.05 });
    expect(relErr(pActive, fx.dics.power_active)).toBeLessThan(1e-4);
    expect(relErr(pBase, fx.dics.power_rest)).toBeLessThan(1e-4);
  });

  it('unit-gain filters return the true power of an isolated source', () => {
    // One source, no noise but a tiny white floor: unit-gain LCMV recovers its variance.
    const n = gain.nChan;
    const j = 500;
    const g1 = Array.from({ length: n }, (_, c) => gain.G[c * gain.nSrc + j]);
    const N = new Float64Array(n * n);
    for (let c = 0; c < n; c++) N[c * n + c] = 1e-4;
    const C = twoSourceCov(g1, g1.map(() => 0), 10, 0, 0, N);
    const f = makeDics(gain, C, { reg: 0, weightNorm: 'unit-gain' });
    expect(filterPower(f, C)[j]).toBeCloseTo(100, 1);
  });
});

describe('MxNE and Gamma-MAP', () => {
  const lf = loadFixed();
  const ico3 = loadIco3();
  const s = fx.sparse;
  const g = pickSources(pickMontage(lf, s.channels), ico3);
  const gain = { G: g.G, nChan: g.nChan, nSrc: g.nSrc };
  const C = Float64Array.from((s.noise_cov as number[][]).flat());
  const data = (s.data as number[][]).map((r) => Float64Array.from(r));

  for (const alpha of [30, 60]) {
    it(`MxNE (α = ${alpha}) matches mne.inverse_sparse.mixed_norm`, () => {
      const ref = s[`mxne_${alpha}`];
      const res = mxne(gain, C, data, { alpha, depth: 0.8, tol: 1e-10, maxIter: 50000 });
      expect(res.converged).toBe(true);
      expect(res.active).toEqual(ref.active);
      expect(relErr(res.X.flatMap((r) => Array.from(r)), (ref.X as number[][]).flat())).toBeLessThan(2e-3);
    });
  }

  it('Gamma-MAP matches mne.inverse_sparse.gamma_map', () => {
    const ref = s['gammamap_0.5'];
    const res = gammaMap(gain, C, data, { alpha: 0.5, depth: 0.8, tol: 1e-6 });
    expect(res.converged).toBe(true);
    // MNE drops sources whose γ is exactly zero only at the next iteration; compare the sources
    // with non-negligible amplitude.
    const big = (ids: number[], X: ArrayLike<number>[]) => {
      const peak = Math.max(...X.map((r) => Math.max(...Array.from(r, Math.abs))));
      return ids.filter((_, k) => Math.max(...Array.from(X[k], Math.abs)) > 1e-3 * peak);
    };
    const mine = big(res.active, res.X);
    const theirs = big(ref.active, (ref.X as number[][]));
    expect(mine).toEqual(theirs);
    const pick = (ids: number[], X: ArrayLike<number>[]) => theirs.flatMap((j) => Array.from(X[ids.indexOf(j)]));
    expect(relErr(pick(res.active, res.X), pick(ref.active, ref.X))).toBeLessThan(2e-3);
  }, 60000); // a few seconds alone, longer when the whole suite runs in parallel
});

describe('MxNE without debiasing', () => {
  it('matches mne.inverse_sparse.mixed_norm(debias=False)', () => {
    const lf = loadFixed();
    const s = fx.sparse;
    const g = pickSources(pickMontage(lf, s.channels), loadIco3());
    const res = mxne({ G: g.G, nChan: g.nChan, nSrc: g.nSrc }, Float64Array.from((s.noise_cov as number[][]).flat()), (s.data as number[][]).map((r) => Float64Array.from(r)), { alpha: 30, debias: false, tol: 1e-10, maxIter: 50000 });
    expect(res.active).toEqual(s.mxne_30_nodebias.active);
    expect(relErr(res.X.flatMap((r) => Array.from(r)), (s.mxne_30_nodebias.X as number[][]).flat())).toBeLessThan(2e-3);
  });
});
