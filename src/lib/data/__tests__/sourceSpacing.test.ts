import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeLeadfield, decodeMesh } from '../sourceModel';
import {
  SPACING_TABLE,
  decodeSpacing,
  dispersionTo,
  median,
  nearestDistance,
  paintOrder,
  peakErrorTo,
  rotatePoints,
  viewRotation,
} from '../sourceSpacing';
import { estimatePair, spacingModel } from '../../../components/demos/source/SSSpacingEffect';

const root = resolve(__dirname, '../../../..');
function pair(name: string) {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const b = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}

describe('source spacing data', () => {
  const d = decodeSpacing(...pair('src_spacing'));
  it('has the ico-5 left hemisphere and half of each spacing table count', () => {
    expect(d.nVertices).toBe(10242);
    expect(d.tris.length).toBe(3 * 20480);
    expect(d.white.length).toBe(3 * 10242);
    for (const s of d.sets) {
      expect(s.n * 2).toBe(SPACING_TABLE[s.name].total);
      expect(s.white.length).toBe(3 * s.n);
    }
    let mx = 0;
    for (const x of d.white) mx = Math.max(mx, Math.abs(x));
    expect(mx).toBeGreaterThan(50); // mm, centred
    expect(mx).toBeLessThan(120);
  });
  it('ico subsets sit on ico-5 vertices', () => {
    const ico4 = d.sets.find((s) => s.name === 'ico4')!;
    for (const i of [0, 100, 2561]) expect(nearestDistance(d.white, ico4.white.subarray(3 * i, 3 * i + 3))).toBeLessThan(0.11);
  });
});

describe('view rotation and painter', () => {
  it('rotation is orthonormal; lateral view puts anterior on the left, top view anterior up', () => {
    for (const [az, el] of [[180, 0], [0, 0], [-90, 89.9], [90, -89.9], [37, 21]]) {
      const R = viewRotation(az, el);
      for (let i = 0; i < 3; i++)
        for (let j = 0; j < 3; j++) {
          const dot = R[3 * i] * R[3 * j] + R[3 * i + 1] * R[3 * j + 1] + R[3 * i + 2] * R[3 * j + 2];
          expect(dot).toBeCloseTo(i === j ? 1 : 0, 6);
        }
    }
    const lat = rotatePoints(viewRotation(180, 0), [0, 1, 0, -1, 0, 0]);
    expect(lat[0]).toBeLessThan(-0.99); // anterior -> screen left
    expect(lat[5]).toBeGreaterThan(0.99); // left side -> towards the viewer
    const top = rotatePoints(viewRotation(-90, 89.9), [0, 1, 0, 1, 0, 0]);
    expect(top[1]).toBeGreaterThan(0.99); // anterior up
    expect(top[3]).toBeGreaterThan(0.99); // right on the right
  });
  it('culls back faces and orders far to near, points after their triangle', () => {
    // two triangles facing the viewer (+z) at depths 0 and 5, one facing away
    const rv = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 5, 1, 0, 5, 0, 1, 5]);
    const tris = [0, 1, 2, 3, 4, 5, 0, 2, 1];
    const rp = new Float32Array([0.2, 0.2, 0]);
    const { order } = paintOrder(rv, tris, rp);
    expect(Array.from(order)).toEqual([0, -1, 1]);
  });
});

describe('localization metrics', () => {
  const pos = [0, 0, 0, 1, 0, 0, 0, 2, 0];
  it('peak error and dispersion against an arbitrary position', () => {
    expect(peakErrorTo([0.1, -3, 1], pos, [0, 0, 0])).toBeCloseTo(1, 12);
    expect(dispersionTo([1, 0, 0], pos, [0, 0, 0])).toBe(0);
    expect(dispersionTo([1, 1, 0], pos, [0, 0, 0])).toBeCloseTo(Math.sqrt(0.5), 12);
    expect(median([3, 1, 2, 10])).toBe(2.5);
  });
});

describe('ico4 vs ico3 estimates (spacing demo)', () => {
  const mesh = decodeMesh(...pair('src_mesh'));
  const fixed = decodeLeadfield(...pair('src_lf_fixed'));
  it('sLORETA: exact with ico4, quantized with ico3, similar dispersion', () => {
    const m = spacingModel(mesh, fixed, 'sLORETA', 8);
    expect(m.sweep.ple4).toBeLessThan(0.5);
    expect(m.sweep.ple3).toBeGreaterThan(m.sweep.near * 0.8);
    expect(m.sweep.sd3 / m.sweep.sd4).toBeGreaterThan(0.75);
    expect(m.sweep.sd3 / m.sweep.sd4).toBeLessThan(1.33);
    const r = estimatePair(mesh, m, 1635);
    expect(r.a.ple).toBeLessThan(1e-9);
    expect(r.inIco3).toBe(false);
  });
});
