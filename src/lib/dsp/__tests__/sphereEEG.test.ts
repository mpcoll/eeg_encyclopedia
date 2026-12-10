import { describe, expect, it } from 'vitest';
import fixture from './fixtures/sphere_eeg_mne.json';
import { FOUR_SHELL, HOMOGENEOUS, spherePotential, type Vec3 } from '../sphereEEG';

// Reference values from mne.make_forward_dipole + apply_forward (data/scripts/make_neural_origins_data.py).
describe('sphere-model EEG potentials match MNE', () => {
  const elec = fixture.electrodes as Vec3[];
  it('uses the same Berg-Scherg parameters', () => {
    expect(FOUR_SHELL.mu).toEqual(fixture.four_shell.mu);
    expect(FOUR_SHELL.lambda).toEqual(fixture.four_shell.lambda);
    expect(HOMOGENEOUS.mu).toEqual(fixture.homogeneous.mu);
    expect(HOMOGENEOUS.lambda).toEqual(fixture.homogeneous.lambda);
  });
  for (const [name, model] of [['four_shell', FOUR_SHELL], ['homogeneous', HOMOGENEOUS]] as const) {
    it(`${name} model`, () => {
      for (const d of fixture.dipoles) {
        const q = (d.ori as number[]).map((o) => o * d.amp) as Vec3;
        const v = spherePotential(d.pos as Vec3, q, elec, model);
        const ref = d[name] as number[];
        const scale = Math.max(...ref.map(Math.abs));
        ref.forEach((r, i) => expect(Math.abs(v[i] - r) / scale).toBeLessThan(1e-6));
      }
    });
  }
});
