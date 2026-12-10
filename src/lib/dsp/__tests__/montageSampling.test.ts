import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { applyWeights, heldOut, montageNames, montageStats, parseMontage1005, relativeError, splineWeights } from '../montageSampling';
import { FOUR_SHELL, spherePotential, type Vec3 } from '../sphereEEG';

const root = resolve(__dirname, '../../../..');
const m = parseMontage1005(JSON.parse(readFileSync(resolve(root, 'public/data/montage_1005.json'), 'utf8')));
const fix = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/montage_mne.json'), 'utf8'));
const el = m.u.map((u) => [u[0] * 0.09, u[1] * 0.09, u[2] * 0.09] as Vec3);
const q = fix.dipole_ori.map((o: number) => o * 10e-9) as Vec3;
const truth = Array.from(spherePotential(fix.dipole_pos_m, q, el, FOUR_SHELL), (v) => v * 1e6);

describe('10-5 positions and spatial sampling', () => {
  it('has the 345 positions and nested dense montages', () => {
    expect(m.names.length).toBe(343);
    expect(m.montages.e128.slice(0, 86)).toEqual(montageNames(m, 'all'));
    expect(m.montages.e256.slice(0, 128)).toEqual(m.montages.e128);
    expect(new Set(m.montages.e256).size).toBe(256);
  });
  it('sphere-model potentials match mne.make_forward_dipole', () => {
    const peak = Math.max(...fix.true_uV.map(Math.abs));
    for (let i = 0; i < truth.length; i++) expect(Math.abs(truth[i] - fix.true_uV[i])).toBeLessThan(1e-4 * peak);
  });
  for (const d of ['19', '32'] as const) {
    it(`spline interpolation from ${d} channels matches Evoked.interpolate_bads`, () => {
      const names = montageNames(m, d);
      const idx = names.map((n) => m.names.indexOf(n));
      const W = splineWeights(idx.map((i) => m.u[i]), m.u);
      const est = applyWeights(W, idx.map((i) => fix.true_uV[i]));
      const ref = fix.interp[d] as number[];
      const scale = Math.max(...ref.map(Math.abs));
      for (let i = 0; i < m.names.length; i++) if (!names.includes(m.names[i])) expect(Math.abs(est[i] - ref[i])).toBeLessThan(1e-4 * scale);
      // electrodes themselves are reproduced up to the smoothing of the regularization (alpha = 1e-5: about 2% of the peak here)
      const elMax = Math.max(...idx.map((i) => Math.abs(fix.true_uV[i])));
      for (const i of idx) expect(Math.abs(est[i] - fix.true_uV[i])).toBeLessThan(0.03 * elMax);
    });
  }
  it('error falls with density for this dipole', () => {
    const errs = (['19', '32', 'all', 'e128'] as const).map((d) => {
      const names = montageNames(m, d);
      const idx = names.map((n) => m.names.indexOf(n));
      const est = applyWeights(splineWeights(idx.map((i) => m.u[i]), m.u), idx.map((i) => truth[i]));
      return relativeError(est, truth, heldOut(m, names));
    });
    for (let k = 1; k < errs.length; k++) expect(errs[k]).toBeLessThan(errs[k - 1]);
  });
  it('montage statistics', () => {
    const s19 = montageStats(m, montageNames(m, '19'));
    const s86 = montageStats(m, montageNames(m, 'all'));
    expect(s19.n).toBe(19);
    expect(s19.medianNeighbourMm).toBeGreaterThan(s86.medianNeighbourMm);
    expect(s19.largestGapMm).toBeGreaterThan(s86.largestGapMm);
    expect(s86.lowestThetaDeg).toBeGreaterThan(s19.lowestThetaDeg);
  });
});
