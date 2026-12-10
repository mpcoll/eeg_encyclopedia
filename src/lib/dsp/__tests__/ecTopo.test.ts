import { describe, expect, it } from 'vitest';
import { interpolate, splineMatrix } from '../../../components/demos/erp/ecTopo';
import fx from './fixtures/ec_spline_mne.json';

type V3 = [number, number, number];

describe('spherical-spline interpolation (erp-components scalp maps)', () => {
  const W = splineMatrix(fx.pos_from as V3[], fx.pos_to as V3[]);
  it('matches MNE _make_interpolation_matrix', () => {
    for (let i = 0; i < fx.to.length; i++)
      for (let j = 0; j < fx.from.length; j++) expect(W[i]![j]).toBeCloseTo(fx.W[i][j], 6);
  });
  it('reproduces a smooth scalp field at the electrodes', () => {
    // A dipolar-looking smooth field; MNE regularizes (alpha = 1e-5), so rough fields are smoothed.
    const v = (fx.pos_from as V3[]).map((u) => 2 * u[1] - u[2] + 0.5 * u[0] * u[1]);
    const at = interpolate(splineMatrix(fx.pos_from as V3[], fx.pos_from as V3[]), v);
    for (let j = 0; j < v.length; j++) expect(Math.abs(at[j] - v[j])).toBeLessThan(0.05); // not exact: MNE regularizes (alpha = 1e-5)
  });
});
