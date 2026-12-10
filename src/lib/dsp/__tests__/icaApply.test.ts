import { describe, expect, it } from 'vitest';
import { applyUnmixing, removeComponents } from '../ica';
import ica from '../../../../public/data/erpcore_ica.json';
import fx from './fixtures/ica_apply.json';

// data/scripts/make_ica_data.py: ICA of a raw ERP CORE recording (MNE, Picard extended), and 2 s of
// the excerpt cleaned with mne.preprocessing.ICA.apply.
describe('ICA applied to real data', () => {
  it('reproduces ICA.apply from the exported matrices', () => {
    const X = (fx.x as number[][]).map((r) => Float64Array.from(r));
    const mixing = (ica.mixing as number[][]).map((r) => Float64Array.from(r));
    const S = applyUnmixing(ica.unmixing as number[][], ica.mean_uv as number[], X);
    const clean = removeComponents(X, mixing, S, fx.drop as number[]);
    let maxErr = 0;
    let maxChange = 0;
    clean.forEach((row, c) =>
      row.forEach((v, t) => {
        maxErr = Math.max(maxErr, Math.abs(v - (fx.clean as number[][])[c][t]));
        maxChange = Math.max(maxChange, Math.abs(X[c][t] - (fx.clean as number[][])[c][t]));
      }),
    );
    expect(maxChange).toBeGreaterThan(50); // the window holds a blink
    expect(maxErr).toBeLessThan(0.01); // µV (rounding of the exported matrices)
  });

  it('has one ICLabel row per component, each summing to 1', () => {
    expect(ica.iclabel.length).toBe(ica.n_components);
    for (const p of ica.iclabel as number[][]) expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 2);
  });
});
