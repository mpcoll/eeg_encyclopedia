/** Circular statistics for inter-trial phase coherence (ITC). */

/** Sample from a von Mises distribution (Best & Fisher, 1979). kappa = 0 gives uniform phases. */
export function vonMises(mu: number, kappa: number, rand: () => number): number {
  if (kappa < 1e-6) return rand() * 2 * Math.PI - Math.PI;
  const a = 1 + Math.sqrt(1 + 4 * kappa * kappa);
  const b = (a - Math.sqrt(2 * a)) / (2 * kappa);
  const r = (1 + b * b) / (2 * b);
  for (;;) {
    const u1 = rand();
    const z = Math.cos(Math.PI * u1);
    const f = (1 + r * z) / (r + z);
    const c = kappa * (r - f);
    const u2 = rand();
    if (c * (2 - c) - u2 > 0 || Math.log(c / u2) + 1 - c >= 0) {
      const u3 = rand();
      const theta = (u3 > 0.5 ? 1 : -1) * Math.acos(f);
      return Math.atan2(Math.sin(theta + mu), Math.cos(theta + mu));
    }
  }
}

export interface ITCStats {
  /** Length of the mean unit vector, in [0, 1]. */
  itc: number;
  /** Angle of the mean vector (rad). */
  angle: number;
  /** Pairwise phase consistency (Vinck et al., 2010): unbiased estimate of ITC². */
  ppc: number;
  /** Rayleigh's Z = N · ITC². */
  z: number;
  /** Rayleigh test p value, large-sample approximation exp(−Z). */
  p: number;
}

export function itcStats(phases: ArrayLike<number>): ITCStats {
  const n = phases.length;
  let c = 0;
  let s = 0;
  for (let i = 0; i < n; i++) {
    c += Math.cos(phases[i]);
    s += Math.sin(phases[i]);
  }
  const itc = Math.hypot(c, s) / n;
  const z = n * itc * itc;
  return { itc, angle: Math.atan2(s, c), ppc: n > 1 ? (n * itc * itc - 1) / (n - 1) : NaN, z, p: Math.exp(-z) };
}

/** Expected ITC of N uniformly random phases (large-N approximation √(π / 4N)). */
export const itcBias = (n: number) => Math.sqrt(Math.PI / (4 * n));

/** ITC above which the Rayleigh test is significant at level alpha (from p ≈ exp(−N·ITC²)). */
export const itcCritical = (n: number, alpha = 0.05) => Math.sqrt(-Math.log(alpha) / n);
