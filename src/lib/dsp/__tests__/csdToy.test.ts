import { describe, expect, it } from 'vitest';
import fixtureJson from './fixtures/csd_toy.json';
import { dipBetween, electrodePotentials, electrodeSpacingCm, fwhm, laplacian, potentialAt, rereference, type RadialSource } from '../csdToy';

interface Case {
  n_elec: number;
  sources: RadialSource[];
  spacing_cm: number;
  v_avg: number[];
  csd: (number | null)[];
}
const fixture = fixtureJson as unknown as { cases: Case[] };
const maxAbs = (a: ArrayLike<number>) => Math.max(...Array.from(a).filter(Number.isFinite).map(Math.abs));

describe('potentials and CSD vs MNE-Python (four-shell sphere) and NumPy', () => {
  for (const c of fixture.cases) {
    it(`${c.n_elec} electrodes, ${c.sources.length} source${c.sources.length > 1 ? 's' : ''}`, () => {
      expect(electrodeSpacingCm(c.n_elec)).toBeCloseTo(c.spacing_cm, 12);
      const v = rereference(electrodePotentials(c.n_elec, c.sources), 'average');
      const vMax = maxAbs(c.v_avg);
      v.forEach((x, i) => expect(Math.abs(x - c.v_avg[i])).toBeLessThan(1e-3 * vMax));
      const csd = laplacian(v, c.spacing_cm);
      const cMax = maxAbs(c.csd.map((x) => x ?? NaN));
      csd.forEach((x, i) => {
        if (c.csd[i] === null) expect(x).toBeNaN();
        else expect(Math.abs(x - (c.csd[i] as number))).toBeLessThan(5e-3 * cMax);
      });
    });
  }
});

describe('properties', () => {
  const src: RadialSource[] = [
    { deg: 20, depth: 0.025, amp: 10 },
    { deg: -10, depth: 0.03, amp: -5 },
  ];
  it('the CSD is the same under every reference', () => {
    const v = electrodePotentials(17, src);
    const h = electrodeSpacingCm(17);
    const ref = laplacian(v, h);
    for (const kind of ['average', 'left'] as const) {
      const c = laplacian(rereference(v, kind), h);
      c.forEach((x, i) => (Number.isFinite(ref[i]) ? expect(x).toBeCloseTo(ref[i], 10) : expect(x).toBeNaN()));
    }
  });
  it('re-referencing subtracts the average or the left electrode', () => {
    const v = electrodePotentials(9, src);
    const a = rereference(v, 'average');
    expect(a.reduce((s, x) => s + x, 0)).toBeCloseTo(0, 12);
    expect(rereference(v, 'left')[0]).toBe(0);
    expect(rereference(v, 'infinity')).toEqual(Float64Array.from(v));
  });
  it('the second difference of a parabola is exact', () => {
    const x = Array.from({ length: 11 }, (_, i) => i * 0.5);
    const c = laplacian(
      x.map((t) => 3 * t * t - 2 * t + 1),
      0.5,
    );
    for (let i = 1; i < 10; i++) expect(c[i]).toBeCloseTo(-6, 10);
  });
  it('potentials scale with the moment and flip with its sign', () => {
    const deg = [-30, 0, 30];
    const a = potentialAt(deg, [{ deg: 5, depth: 0.02, amp: 10 }]);
    const b = potentialAt(deg, [{ deg: 5, depth: 0.02, amp: -20 }]);
    a.forEach((x, i) => expect(b[i]).toBeCloseTo(-2 * x, 12));
  });
  it('dip: 0 for one peak, 1 for a fall to zero, above 1 for a sign change', () => {
    const x = [-3, -2, -1, 0, 1, 2, 3];
    expect(dipBetween(x, [0, 1, 2, 3, 2, 1, 0], 0)).toBeCloseTo(0, 12);
    expect(dipBetween(x, [0, 2, 1, 0, 1, 2, 0], 0)).toBeCloseTo(1, 12);
    expect(dipBetween(x, [0, 2, 0, -1, 1, 4, 0], 0)).toBeCloseTo(1.5, 12);
  });
  it('FWHM of a sampled triangle', () => {
    const x = Array.from({ length: 401 }, (_, i) => -2 + i * 0.01);
    expect(fwhm(x, x.map((t) => Math.max(0, 1 - Math.abs(t))))).toBeCloseTo(1, 6);
  });
  it('deeper sources give broader potentials and much weaker CSD', () => {
    const deg = Array.from({ length: 641 }, (_, i) => -80 + 0.25 * i);
    const x = deg.map((d) => (d * Math.PI * 9) / 180);
    const h = (0.25 * Math.PI * 9) / 180;
    const at = (depth: number) => {
      const v = potentialAt(deg, [{ deg: 0, depth, amp: 10 }]);
      const c = laplacian(v, h);
      return { wV: fwhm(x, v), wC: fwhm(x, Array.from(c, (t) => (Number.isFinite(t) ? t : 0))), pV: maxAbs(v), pC: maxAbs(c) };
    };
    const s = at(0.02);
    const d = at(0.04);
    expect(d.wV).toBeGreaterThan(s.wV);
    expect(s.wC).toBeLessThan(s.wV / 3);
    expect(s.pC / d.pC).toBeGreaterThan(3 * (s.pV / d.pV));
  });
});
