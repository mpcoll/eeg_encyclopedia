/**
 * Simulations of the source-space group-statistics demos (React-free, shared with the tests).
 * Every simulated participant has one source on the template, with an amplitude that varies across
 * participants, optionally displaced by up to `jitter` metres (a stand-in for anatomical
 * variability), plus noise drawn from the real ERP CORE N170 noise covariance of an average.
 */
import { vertexDistance, type Leadfield, type SourceMesh } from '../../../lib/data/sourceModel';
import type { LinearInverse } from '../../../lib/dsp/inverse';
import { gaussian, rng } from '../../../lib/dsp/random';
import { choleskyRidge, colouredNoise } from './saShared';

export interface GroupSimConfig {
  nSubjects: number;
  /** Mean source amplitude (nA·m); each participant gets amp·(1 + 0.3·N(0, 1)). 0 = null data. */
  amp: number;
  /** Largest displacement of the source (m), drawn uniformly among ico-3 sources within it. */
  jitter: number;
  /** ico-4 vertex of the true source (an ico-3 source). */
  source: number;
  seed: number;
}

/**
 * Per-participant estimates at the 1284 ico-3 sources (rows of K at mesh.ico3), one value each
 * (the effect in a time window). Uses one random stream for displacements and one Gaussian stream
 * for amplitudes and noise, in this order per participant: displacement, amplitude, 28 noise draws.
 */
export function simulateGroup(mesh: SourceMesh, lf: Leadfield, op: LinearInverse, noiseCov: ArrayLike<number>, cfg: GroupSimConfig): Float64Array[] {
  const n = lf.nChan;
  const L = choleskyRidge(noiseCov, n);
  const rand = rng(cfg.seed);
  const gauss = gaussian(rng(cfg.seed + 1));
  const ico3 = Array.from(mesh.ico3);
  const cand = cfg.jitter > 0 ? ico3.filter((u) => mesh.hemi[u] === mesh.hemi[cfg.source] && vertexDistance(mesh, u, cfg.source) <= cfg.jitter + 1e-9) : [cfg.source];
  const out: Float64Array[] = [];
  for (let s = 0; s < cfg.nSubjects; s++) {
    const v = cfg.jitter > 0 ? cand[Math.floor(rand() * cand.length)] : cfg.source;
    const a = cfg.amp * (1 + 0.3 * gauss());
    const x = colouredNoise(L, n, gauss);
    for (let c = 0; c < n; c++) x[c] += a * lf.G[c * lf.nSrc + v];
    const est = new Float64Array(ico3.length);
    ico3.forEach((j, k) => {
      let sum = 0;
      for (let c = 0; c < n; c++) sum += op.K[j * n + c] * x[c];
      est[k] = sum;
    });
    out.push(est);
  }
  return out;
}

/** One-sample t of every source under random sign flips: the largest |t| of each permutation. */
export function maxTNull(X: Float64Array[], nPerm: number, seed: number): Float64Array {
  const n = X.length;
  const m = X[0].length;
  const ss = new Float64Array(m);
  for (const x of X) for (let j = 0; j < m; j++) ss[j] += x[j] * x[j];
  const rand = rng(seed);
  const out = new Float64Array(nPerm);
  const sum = new Float64Array(m);
  for (let p = 0; p < nPerm; p++) {
    sum.fill(0);
    for (let i = 0; i < n; i++) {
      const sg = p === 0 || rand() < 0.5 ? 1 : -1;
      const x = X[i];
      for (let j = 0; j < m; j++) sum[j] += sg * x[j];
    }
    let mx = 0;
    for (let j = 0; j < m; j++) {
      const mean = sum[j] / n;
      const v = (ss[j] - n * mean * mean) / (n - 1);
      const t = v > 0 ? Math.abs(mean / Math.sqrt(v / n)) : 0;
      if (t > mx) mx = t;
    }
    out[p] = mx;
  }
  return out;
}

/** Upper (1 − alpha) quantile of a sample (alpha = 0.05 → 95th percentile), as the threshold. */
export function quantile(x: ArrayLike<number>, q: number): number {
  const s = Float64Array.from(x).sort();
  const i = Math.min(s.length - 1, Math.max(0, Math.ceil(q * s.length) - 1));
  return s[i];
}
