/**
 * Magnetic field outside a spherically symmetric conductor (Sarvas, 1987), as MNE-Python computes it
 * for sphere models (mne/forward/_compute_forward_numba.py, _do_sphere_field). It does not depend on
 * the conductivities or radii of the shells, and a radial dipole produces no field outside the
 * sphere. Tested against MNE in __tests__/sphereMEG.test.ts.
 */
import type { Vec3 } from './sphereEEG';

const MU0_OVER_4PI = 1e-7;
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/**
 * Component of B (T) along `normals` at sensor positions `sensors` (m, sphere centred at the origin),
 * for a dipole at `pos` (m) with moment `q` (A·m).
 */
export function sphereField(pos: Vec3, q: Vec3, sensors: Vec3[], normals: Vec3[]): Float64Array {
  const out = new Float64Array(sensors.length);
  const qxr0 = cross(q, pos);
  for (let s = 0; s < sensors.length; s++) {
    const r = sensors[s];
    const av: Vec3 = [r[0] - pos[0], r[1] - pos[1], r[2] - pos[2]];
    const a = Math.sqrt(dot(av, av));
    const rn = Math.sqrt(dot(r, r));
    const ar = dot(av, r);
    const F = a * (rn * a + ar);
    // ∇F = (a²/r + a·r/a + 2a + 2r) r − (a + 2r + a·r/a) r0
    const c1 = (a * a) / rn + ar / a + 2 * a + 2 * rn;
    const c2 = a + 2 * rn + ar / a;
    const gradF: Vec3 = [c1 * r[0] - c2 * pos[0], c1 * r[1] - c2 * pos[1], c1 * r[2] - c2 * pos[2]];
    const k = dot(qxr0, r);
    const n = normals[s];
    out[s] = (MU0_OVER_4PI / (F * F)) * (F * dot(qxr0, n) - k * dot(gradF, n));
  }
  return out;
}
