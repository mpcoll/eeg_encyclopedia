import { describe, expect, it } from 'vitest';
import { MNE_SHELLS, capHalfAngle, radialCapPotential, radialDipolePotential } from '../sphereSeries';
import { FOUR_SHELL, spherePotential, type Vec3 } from '../sphereEEG';

// The Berg-Scherg parameters used by MNE (and sphereEEG.ts) are fitted to this exact series on the
// scalp (MNE reports a residual variance of 0.0035 %), so the two must agree there.
describe('multi-shell series', () => {
  const thetas = [0, 0.2, 0.5, 0.9, 1.4, 2.0];
  it('matches the Berg-Scherg (MNE) scalp potential of a radial dipole', () => {
    for (const rq of [0.03, 0.06, 0.076]) {
      const series = radialDipolePotential(rq, 1e-8, thetas.map((t) => ({ r: 0.09, theta: t })));
      const berg = spherePotential([0, 0, rq], [0, 0, 1e-8], thetas.map((t) => [0.09 * Math.sin(t), 0, 0.09 * Math.cos(t)] as Vec3), FOUR_SHELL);
      const scale = Math.max(...Array.from(berg, Math.abs));
      thetas.forEach((_, i) => expect(Math.abs(series[i] - berg[i]) / scale).toBeLessThan(2e-3));
    }
  });
  it('is continuous across the shell boundaries', () => {
    for (const r of MNE_SHELLS.radii.slice(0, 3)) {
      const [lo, hi] = radialDipolePotential(0.07, 1e-8, [{ r: r - 1e-9, theta: 0.3 }, { r: r + 1e-9, theta: 0.3 }]);
      expect(Math.abs(lo - hi) / Math.abs(lo)).toBeLessThan(1e-5);
    }
  });
  it('a small cap equals a point dipole of the same total moment', () => {
    const area = 1e-8; // 0.01 mm²
    const th0 = capHalfAngle(0.076, area);
    const pts = thetas.map((t) => ({ r: 0.09, theta: t }));
    const cap = radialCapPotential(0.076, th0, 1e-3, pts);
    const dip = radialDipolePotential(0.076, 1e-3 * area, pts);
    thetas.forEach((_, i) => expect(Math.abs(cap[i] - dip[i]) / Math.abs(dip[0])).toBeLessThan(1e-4));
  });
  it('a 10 cm² cap matches a sum of MNE dipoles', () => {
    // 0.5 nAm/mm² (5e-4 A·m/m²) on a 10 cm² cap 1.4 cm below the scalp: 175.4 µV at the vertex,
    // from a sum of about 1300 discrete radial dipoles with MNE's sphere model (mne.forward internals).
    const v = radialCapPotential(0.076, capHalfAngle(0.076, 10e-4), 5e-4, [{ r: 0.09, theta: 0 }]);
    expect(v[0] * 1e6).toBeCloseTo(175.4, 0);
  });
});
