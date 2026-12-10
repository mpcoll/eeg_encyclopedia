import { readFileSync, existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeHeadModels, decodeLeadfield, decodeMesh, nearestIco3, pickMontage } from '../sourceModel';
import { NS, cancellationIndex, dipoleCurve } from '../../../components/demos/source/SSCancellation';
import { tangentBasis } from '../../../components/demos/source/SSOrientation';

const root = resolve(__dirname, '../../../..');
function pair(name: string) {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const b = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}

describe('source-space demos', () => {
  const mesh = decodeMesh(...pair('src_mesh'));
  const lf = pickMontage(decodeLeadfield(...pair('src_lf_fixed')), '64');
  const norms = new Float64Array(lf.nSrc);
  for (let c = 0; c < lf.nChan; c++) for (let j = 0; j < lf.nSrc; j++) norms[j] += lf.G[c * lf.nSrc + j] ** 2;
  norms.forEach((x, j) => (norms[j] = Math.sqrt(x)));

  it('cancellation index: 0 for one source, 1 for two opposite copies, within [0, 1]', () => {
    expect(cancellationIndex(lf, norms, [100], [3]).ic).toBe(0);
    expect(cancellationIndex(lf, norms, [100, 100], [1, -1]).ic).toBeCloseTo(1, 12);
    const r = cancellationIndex(lf, norms, [1, 2, 3, 4], [1, -2, 0.5, 1]);
    expect(r.ic).toBeGreaterThanOrEqual(0);
    expect(r.ic).toBeLessThanOrEqual(1);
  });

  it('random-dipole cancellation reproduces Ahlfors et al. (about 0.5 for 5, near 1 for all)', () => {
    const c = dipoleCurve(lf, 100, 7);
    expect(c[NS.indexOf(5)]).toBeGreaterThan(0.4);
    expect(c[NS.indexOf(5)]).toBeLessThan(0.55);
    expect(c[c.length - 1]).toBeGreaterThan(0.97);
    for (let i = 1; i < c.length; i++) expect(c[i]).toBeGreaterThan(c[i - 1] - 0.01);
  });

  it('tangent basis is orthonormal and perpendicular to the normal', () => {
    for (const v of [0, 1635, 4000]) {
      const n: [number, number, number] = [mesh.normals[3 * v], mesh.normals[3 * v + 1], mesh.normals[3 * v + 2]];
      const [a, b] = tangentBasis(n);
      const dot = (x: number[], y: number[]) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
      expect(dot(a, n)).toBeCloseTo(0, 6);
      expect(dot(b, n)).toBeCloseTo(0, 6);
      expect(dot(a, b)).toBeCloseTo(0, 6);
      expect(dot(a, a)).toBeCloseTo(1, 6);
      expect(dot(b, b)).toBeCloseTo(1, 4);
    }
  });

  it('nearestIco3 maps ico-3 vertices to themselves', () => {
    for (const k of [0, 500, 1283]) expect(nearestIco3(mesh, mesh.ico3[k])).toBe(k);
  });

  it.skipIf(!existsSync(resolve(root, 'public/data/src_headmodels.json')))('head-model data: sizes, reference and conductivity ordering', () => {
    const hm = decodeHeadModels(...pair('src_headmodels'));
    expect(hm.nChan).toBe(64);
    expect(hm.nSrc).toBe(1284);
    const med = (G: Float64Array) => {
      const n = new Float64Array(hm.nSrc);
      for (let c = 0; c < hm.nChan; c++) for (let j = 0; j < hm.nSrc; j++) n[j] += G[c * hm.nSrc + j] ** 2;
      return Float64Array.from(n, Math.sqrt).sort()[hm.nSrc >> 1];
    };
    // a more resistive skull (higher ratio) weakens every map
    expect(med(hm.G.bem15)).toBeGreaterThan(med(hm.G.bem25));
    expect(med(hm.G.bem25)).toBeGreaterThan(med(hm.G.bem50));
    expect(med(hm.G.bem50)).toBeGreaterThan(med(hm.G.bem80));
    // average reference: every column sums to zero
    let s = 0;
    for (let c = 0; c < hm.nChan; c++) s += hm.G.bem25[c * hm.nSrc + 10];
    expect(Math.abs(s)).toBeLessThan(1e-4);
    expect(hm.pairs.length).toBe(3);
    for (const p of hm.pairs) expect(hm.fits[p].disp.length).toBe(3 * hm.fitIdx.length);
  });
});
