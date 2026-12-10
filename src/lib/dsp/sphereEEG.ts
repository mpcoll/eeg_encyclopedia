/**
 * EEG potential of a current dipole in a spherical head model, computed exactly as MNE-Python does
 * (mne/forward/_compute_forward_numba.py, _do_eeg_spherepot_coil): a multi-shell sphere is
 * approximated by three dipoles in a homogeneous sphere (Berg & Scherg, 1994). Tested against
 * mne.make_forward_dipole in __tests__/sphereEEG.test.ts.
 */

export type Vec3 = [number, number, number];

export interface BergParams {
  mu: number[];
  lambda: number[];
}

/** mne.make_sphere_model(head_radius=0.09): brain, CSF, skull, scalp at 0.90/0.92/0.97/1.00 × 9 cm, 0.33/1.0/0.004/0.33 S/m. */
export const FOUR_SHELL: BergParams = {
  mu: [0.9446224914319291, 0.6675736775207274, -0.2947571363129532],
  lambda: [0.4159582930294513, 2.0706406807079416, -0.03093351110643307],
};

/** A homogeneous 9 cm sphere of 0.33 S/m (no skull), with the same Berg-Scherg fit. */
export const HOMOGENEOUS: BergParams = {
  mu: [0.9999979999998714, 0.9153329583468877, 0.4504125967368056],
  lambda: [3.030449091972012, -0.00018162706274617567, 3.5565393764413236e-5],
};

/** Dipoles must lie inside the innermost sphere (brain surface) of both models. */
export const INNER_RADIUS = 0.081;
export const HEAD_RADIUS = 0.09;

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/**
 * Potential (V, relative to infinity) at each electrode position (m, sphere centred at the origin)
 * for a dipole at `pos` (m) with moment `q` (A·m).
 */
export function spherePotential(pos: Vec3, q: Vec3, electrodes: Vec3[], model: BergParams): Float64Array {
  const out = new Float64Array(electrodes.length);
  if (Math.sqrt(dot(pos, pos)) >= INNER_RADIUS) return out;
  for (let e = 0; e < electrodes.length; e++) {
    const p = electrodes[e];
    const r2 = dot(p, p);
    const r = Math.sqrt(r2);
    let v0 = 0;
    let v1 = 0;
    let v2 = 0;
    for (let k = 0; k < model.mu.length; k++) {
      const rd: Vec3 = [model.mu[k] * pos[0], model.mu[k] * pos[1], model.mu[k] * pos[2]];
      const rd2 = dot(rd, rd);
      if (rd2 === 0) continue;
      const av: Vec3 = [p[0] - rd[0], p[1] - rd[1], p[2] - rd[2]];
      const a = Math.sqrt(dot(av, av));
      const a3 = 2 / (a * a * a);
      const rrd = dot(p, rd);
      const ra = r2 - rrd;
      const rda = rrd - rd2;
      const F = a * (r * a + ra);
      const c1 = a3 * rda + 1 / a - 1 / r;
      const c2 = a3 + (a + r) / (r * F);
      const m1 = (model.lambda[k] / rd2) * (c1 - c2 * rrd);
      const m2 = (model.lambda[k] / rd2) * (c2 * rd2);
      v0 += m1 * rd[0] + m2 * p[0];
      v1 += m1 * rd[1] + m2 * p[1];
      v2 += m1 * rd[2] + m2 * p[2];
    }
    out[e] = ((v0 * q[0] + v1 * q[1] + v2 * q[2]) * 0.25) / Math.PI;
  }
  return out;
}
