import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeMesh } from '../../data/sourceModel';
import { coregModel, cortexError, displaceElectrodes, meanElectrodeError, sphereGain, type CapError } from '../coregError';
import type { Vec3 } from '../sphereEEG';

const root = resolve(__dirname, '../../../..');
function pair(name: string) {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const b = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}
const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/coreg_mne.json'), 'utf8'));
const check = JSON.parse(readFileSync(resolve(root, 'public/data/src_coreg_check.json'), 'utf8'));

describe('electrode-position errors (sphere model, as MNE)', () => {
  const mesh = decodeMesh(...pair('src_mesh'));
  const names: string[] = fx.channels;
  const lower = mesh.electrodes.names.map((n) => n.toLowerCase());
  const u: Vec3[] = names.map((n) => {
    const e = lower.indexOf(n.toLowerCase());
    return [mesh.electrodes.u[3 * e], mesh.electrodes.u[3 * e + 1], mesh.electrodes.u[3 * e + 2]];
  });
  const R: number = fx.radius;
  const centre = fx.centre as Vec3;

  it('moves the electrodes as the Python script does', () => {
    for (const c of fx.cases) {
      if (c.kind === 'none') continue;
      const ud = displaceElectrodes(u, c.kind as CapError, c.d_mm * 1e-3, R);
      ud.forEach((v, i) => v.forEach((x, k) => expect(x).toBeCloseTo(c.u[i][k], 8)));
    }
    const back = displaceElectrodes(u, 'backward', 0.01, R);
    expect(meanElectrodeError(u, back, R) * 1e3).toBeCloseTo(check.conditions.find((c: { key: string }) => c.key === 'backward_10').mean_electrode_error_mm, 1);
  });

  it('matches mne.make_forward_dipole with mne.make_sphere_model(r0, head_radius)', () => {
    for (const c of fx.cases) {
      const ud: Vec3[] = c.u;
      const g = sphereGain(mesh, centre, R, ud, fx.sources);
      let maxAbs = 0;
      let maxErr = 0;
      for (let ch = 0; ch < g.nChan; ch++)
        for (let k = 0; k < g.nSrc; k++) {
          const ref = c.G[ch][k];
          maxAbs = Math.max(maxAbs, Math.abs(ref));
          maxErr = Math.max(maxErr, Math.abs(g.G[ch * g.nSrc + k] - ref));
        }
      expect(maxErr / maxAbs).toBeLessThan(1e-5);
    }
  });

  it('reproduces MNE apply_inverse on the whole cortex (sLORETA, 64 electrodes)', async () => {
    const m = coregModel(mesh, names, 'sLORETA');
    const ref = fx.whole_cortex_sphere.sLORETA;
    for (const [kind, d] of [['backward', 20], ['jitter', 10]] as const) {
      const res = (await cortexError(m, displaceElectrodes(u, kind, d * 1e-3, R), mesh.ico3, { chunk: 2000 }))!;
      const moved = (100 * res.shift.filter((s) => s > 0).length) / res.shift.length;
      const mean = (1e3 * res.shift.reduce((a, b) => a + b, 0)) / res.shift.length;
      const r = ref[`${kind}_${d}`];
      expect(Math.abs(moved - r.moved_pct)).toBeLessThan(1);
      expect(Math.abs(mean - r.shift_mean_mm)).toBeLessThan(0.3);
    }
    expect(ref.ple0_mean_mm).toBeLessThan(0.5);
  }, 60000);
});
