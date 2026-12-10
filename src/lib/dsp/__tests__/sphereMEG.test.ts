import { describe, expect, it } from 'vitest';
import fixture from './fixtures/what_eeg_sees_mne.json';
import { sphereField } from '../sphereMEG';
import { FOUR_SHELL, spherePotential, type Vec3 } from '../sphereEEG';

// Reference values from mne.make_forward_dipole with a 4-shell sphere model
// (data/scripts/make_what_eeg_sees_fixtures.py): radial point magnetometers 2 cm above the scalp.
describe('sphere-model MEG fields match MNE', () => {
  const units = fixture.units as Vec3[];
  const sensors = units.map((u) => u.map((c) => c * 0.11) as Vec3);
  it('radial magnetometers', () => {
    for (const d of fixture.dipoles) {
      const q = (d.ori as number[]).map((o) => o * d.amp) as Vec3;
      const b = sphereField(d.pos as Vec3, q, sensors, units);
      const scale = Math.max(...d.meg.map(Math.abs), 1e-30);
      d.meg.forEach((r, i) => expect(Math.abs(b[i] - r) / Math.max(scale, 1e-15)).toBeLessThan(1e-6));
    }
  });
  it('a radial dipole produces no field', () => {
    const b = sphereField([0, 0, 0.07], [0, 0, 1e-8], sensors, units);
    b.forEach((v) => expect(Math.abs(v)).toBeLessThan(1e-25));
  });
  it('EEG potentials from the same call agree with sphereEEG', () => {
    const elec = units.map((u) => u.map((c) => c * 0.09) as Vec3);
    for (const d of fixture.dipoles) {
      const q = (d.ori as number[]).map((o) => o * d.amp) as Vec3;
      const v = spherePotential(d.pos as Vec3, q, elec, FOUR_SHELL);
      const scale = Math.max(...d.eeg.map(Math.abs));
      d.eeg.forEach((r, i) => expect(Math.abs(v[i] - r) / scale).toBeLessThan(1e-6));
    }
  });
});
