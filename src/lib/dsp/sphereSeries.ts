/**
 * Exact potential of radial current dipoles in a multi-shell spherical head, by Legendre series,
 * anywhere at or outside the source radius (brain surface, skull, scalp). Used where the Berg-Scherg
 * approximation of sphereEEG.ts (valid on the scalp only) is not enough, e.g. to compare the
 * potential on the brain surface (as an ECoG grid records it) with the potential on the scalp.
 *
 * In each shell the n-th term is (A rⁿ + B r^-(n+1)) Pₙ(cos θ); the coefficients follow from
 * continuity of the potential and of the normal current density at each interface, and from no
 * current leaving the scalp. Sources are radial dipoles on the z axis or uniform caps of radial
 * dipoles centred on it (axisymmetric). Potentials are relative to infinity, like MNE's.
 * Checked against the Berg-Scherg/MNE scalp potentials in __tests__/sphereSeries.test.ts.
 */

export interface Shells {
  /** Outer radius of each shell (m), innermost first. */
  radii: number[];
  /** Conductivity of each shell (S/m). */
  sigma: number[];
}

/** mne.make_sphere_model(head_radius=0.09): brain, CSF, skull, scalp. */
export const MNE_SHELLS: Shells = { radii: [0.081, 0.0828, 0.0873, 0.09], sigma: [0.33, 1.0, 0.004, 0.33] };

interface Coefs {
  /** In shell k: V_n(x) = alpha[k][n] (x/xr[k])ⁿ + beta[k][n] (xr[k]/x)^(n+1), with x = r / R_outer. */
  alpha: Float64Array[];
  beta: Float64Array[];
  xr: number[];
}

/**
 * Series coefficients for a unit radial dipole (1 A·m, pointing outwards) at radius rq. The boundary
 * conditions are carried inwards as the ratio Z = σ r ∂V/∂r / V (continuous across interfaces, 0 at
 * the scalp), which stays bounded for high orders; potentials are then carried outwards.
 */
function radialCoefs(rq: number, shells: Shells, nMax: number): Coefs {
  const K = shells.radii.length;
  const R = shells.radii[K - 1];
  const xq = rq / R;
  const xs = shells.radii.map((r) => r / R);
  const sg = shells.sigma;
  const alpha = Array.from({ length: K }, () => new Float64Array(nMax + 1));
  const beta = Array.from({ length: K }, () => new Float64Array(nMax + 1));
  // Reference radius of each shell: its outer radius for the innermost one, its inner radius otherwise.
  const xr = xs.map((x, k) => (k === 0 ? x : xs[k - 1]));
  const pre = 1 / (4 * Math.PI * sg[0] * R * R);
  const tIn = new Float64Array(K);
  for (let n = 1; n <= nMax; n++) {
    // Inwards: Z at the outer boundary of shell k, then the ratio t = β/α at its inner boundary.
    let Z = 0;
    for (let k = K - 1; k >= 1; k--) {
      const t = (sg[k] * n - Z) / (Z + sg[k] * (n + 1));
      const ti = t * (xs[k] / xs[k - 1]) ** (2 * n + 1);
      tIn[k] = ti;
      Z = Number.isFinite(ti) ? (sg[k] * (n - (n + 1) * ti)) / (1 + ti) : -sg[k] * (n + 1);
    }
    // Shell 1 at its outer radius: the source term β is known, α follows from Z.
    const b1 = (pre * n * (xq / xs[0]) ** (n - 1)) / (xs[0] * xs[0]);
    const a1 = (b1 * (Z + sg[0] * (n + 1))) / (sg[0] * n - Z);
    alpha[0][n] = a1;
    beta[0][n] = b1;
    // Outwards: the potential is continuous at each interface.
    let V = a1 + b1;
    for (let k = 1; k < K; k++) {
      const ti = tIn[k];
      const a = Number.isFinite(ti) ? V / (1 + ti) : 0;
      const b = Number.isFinite(ti) ? ti * a : V;
      alpha[k][n] = a;
      beta[k][n] = b;
      V = a * (xs[k] / xs[k - 1]) ** n + b * (xs[k - 1] / xs[k]) ** (n + 1);
    }
  }
  return { alpha, beta, xr };
}

/** Legendre polynomials P₀…P_nMax at mu. */
function legendre(mu: number, nMax: number): Float64Array {
  const P = new Float64Array(nMax + 2);
  P[0] = 1;
  P[1] = mu;
  for (let n = 1; n <= nMax; n++) P[n + 1] = ((2 * n + 1) * mu * P[n] - n * P[n - 1]) / (n + 1);
  return P;
}

export interface FieldPoint {
  /** Radius (m), at or above the source radius. */
  r: number;
  /** Angle from the z axis (rad). */
  theta: number;
}

function evaluate(c: Coefs, weights: Float64Array, points: FieldPoint[], shells: Shells, nMax: number): Float64Array {
  const R = shells.radii[shells.radii.length - 1];
  const out = new Float64Array(points.length);
  points.forEach((p, i) => {
    const k = Math.max(0, shells.radii.findIndex((rad) => p.r <= rad + 1e-12));
    const x = p.r / R;
    const up = x / c.xr[k];
    const P = legendre(Math.cos(p.theta), nMax);
    let v = 0;
    for (let n = 1; n <= nMax; n++) {
      const term = c.alpha[k][n] * up ** n + c.beta[k][n] / up ** (n + 1);
      if (term !== 0) v += weights[n] * term * P[n];
    }
    out[i] = v;
  });
  return out;
}

/** Potential (V) of a radial dipole of moment p (A·m) at radius rq on the z axis. */
export function radialDipolePotential(rq: number, p: number, points: FieldPoint[], shells: Shells = MNE_SHELLS, nMax = 400): Float64Array {
  const c = radialCoefs(rq, shells, nMax);
  return evaluate(c, new Float64Array(nMax + 1).fill(p), points, shells, nMax);
}

/** Area (m²) of a spherical cap of radius rc and half-angle theta0. */
export const capArea = (rc: number, theta0: number) => 2 * Math.PI * rc * rc * (1 - Math.cos(theta0));
/** Half-angle of the cap of radius rc with the given area (m²). */
export const capHalfAngle = (rc: number, area: number) => Math.acos(1 - area / (2 * Math.PI * rc * rc));

/**
 * Potential (V) of a uniform cap of radial dipoles (moment density `density` in A·m per m² of
 * cortex) on a sphere of radius rc, centred on the z axis, with half-angle theta0.
 */
export function radialCapPotential(rc: number, theta0: number, density: number, points: FieldPoint[], shells: Shells = MNE_SHELLS, nMax = 800): Float64Array {
  const c = radialCoefs(rc, shells, nMax);
  // ∫cap Pₙ(cos γ) dΩ' = 2π Pₙ(cos θ) Iₙ, with Iₙ = ∫_{cos θ0}^1 Pₙ(μ) dμ = (P_{n−1} − P_{n+1})(cos θ0) / (2n+1).
  const P0 = legendre(Math.cos(theta0), nMax + 1);
  const w = new Float64Array(nMax + 1);
  for (let n = 1; n <= nMax; n++) w[n] = density * rc * rc * 2 * Math.PI * ((P0[n - 1] - P0[n + 1]) / (2 * n + 1));
  return evaluate(c, w, points, shells, nMax);
}

/** Scalp potential of a unit radial dipole at radius rq, per Legendre order: V(θ) = Σ gₙ Pₙ(cos θ). */
export function scalpGains(rq: number, shells: Shells = MNE_SHELLS, nMax = 400): Float64Array {
  const c = radialCoefs(rq, shells, nMax);
  const K = shells.radii.length;
  const up = 1 / c.xr[K - 1];
  const g = new Float64Array(nMax + 1);
  for (let n = 1; n <= nMax; n++) g[n] = c.alpha[K - 1][n] * up ** n + c.beta[K - 1][n] / up ** (n + 1);
  return g;
}

/**
 * Density (A·m per m², outward) of the layer of radial dipoles on the sphere of radius rc that
 * produces exactly the same scalp potential as one radial dipole of moment p at radius rq < rc on
 * the z axis, at angles `thetas` from the axis. Order n = 0 (a uniform layer) produces no potential
 * outside the layer and is set by `uniform`.
 */
export function equivalentLayerDensity(rq: number, rc: number, p: number, thetas: number[], uniform = 0, shells: Shells = MNE_SHELLS, nMax = 300): Float64Array {
  const gq = scalpGains(rq, shells, nMax);
  const gc = scalpGains(rc, shells, nMax);
  const rho = new Float64Array(nMax + 1);
  for (let n = 1; n <= nMax; n++) {
    const r = (p * gq[n] * (2 * n + 1)) / (4 * Math.PI * rc * rc * gc[n]);
    rho[n] = Number.isFinite(r) ? r : 0;
  }
  return Float64Array.from(thetas, (t) => {
    const P = legendre(Math.cos(t), nMax);
    let s = uniform;
    for (let n = 1; n <= nMax; n++) s += rho[n] * P[n];
    return s;
  });
}
