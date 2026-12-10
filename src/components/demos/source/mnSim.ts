/**
 * Computations behind the source/minimum-norm demos (pure, so that tests and the page captions use
 * exactly the numbers the browser shows).
 */
import { makeMinNorm, psf, resolutionMetrics, spatialDispersion, type LinearInverse, type MinNormMethod } from '../../../lib/dsp/inverse';
import { gaussian, rng } from '../../../lib/dsp/random';
import { pickSources, type Leadfield, type SourceMesh } from '../../../lib/data/sourceModel';
import { absArgmax, adHocCov, distMm, gainNorms } from './mnShared';

/** Strength of the simulated source (nA·m). */
export const SIM_AMPLITUDE = 20;
export const SIM_SEED = 11;

/** Scalp data (µV, average reference) of one source of SIM_AMPLITUDE nA·m plus white noise of
 * standard deviation `noiseSd` µV per channel (before the average reference). */
export function explorerData(lf: Leadfield, vertex: number, noiseSd: number, seed = SIM_SEED): { x: Float64Array; signalRms: number; noiseRms: number } {
  const n = lf.nChan;
  const x = new Float64Array(n);
  for (let c = 0; c < n; c++) x[c] = lf.G[c * lf.nSrc + vertex] * SIM_AMPLITUDE;
  const noise = new Float64Array(n);
  if (noiseSd > 0) {
    const g = gaussian(rng(seed));
    for (let c = 0; c < n; c++) noise[c] = g() * noiseSd;
    const m = noise.reduce((a, b) => a + b, 0) / n;
    for (let c = 0; c < n; c++) noise[c] -= m;
  }
  let ps = 0;
  let pn = 0;
  for (let c = 0; c < n; c++) {
    ps += x[c] * x[c];
    pn += noise[c] * noise[c];
    x[c] += noise[c];
  }
  return { x, signalRms: Math.sqrt(ps / n), noiseRms: Math.sqrt(pn / n) };
}

/** Operator for the explorer: ad hoc noise covariance (0.2 µV), λ² = 1/snr², depth exponent. */
export function explorerOperator(lf: Leadfield, method: MinNormMethod, depth: number, snr: number): LinearInverse {
  return makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, adHocCov(lf.nChan), method, { lambda2: 1 / (snr * snr), depth: depth > 0 ? depth : null });
}

export interface ExplorerSummary {
  est: Float64Array;
  peak: number;
  peakValue: number;
  /** Value at the true source. */
  trueValue: number;
  pleMm: number;
  sdMm: number;
}

export function explorerSummary(mesh: SourceMesh, inv: LinearInverse, x: ArrayLike<number>, vertex: number): ExplorerSummary {
  const est = inv.apply(x);
  const peak = absArgmax(est);
  return {
    est,
    peak,
    peakValue: est[peak],
    trueValue: est[vertex],
    pleMm: distMm(mesh, peak, vertex),
    sdMm: 1000 * spatialDispersion(est, vertex, mesh.pos),
  };
}

/** Noise-free estimate of a unit source (the point-spread function), for tests. */
export function noiseFreePsf(lf: Leadfield, inv: LinearInverse, vertex: number): Float64Array {
  return psf(inv, { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, vertex);
}

export type SweepMethod = 'MNE0' | MinNormMethod;
export const SWEEP_METHODS: SweepMethod[] = ['MNE0', 'MNE', 'dSPM', 'sLORETA', 'eLORETA'];
export const SWEEP_LABEL: Record<SweepMethod, string> = {
  MNE0: 'MNE, no depth weighting',
  MNE: 'MNE, depth 0.8',
  dSPM: 'dSPM',
  sLORETA: 'sLORETA',
  eLORETA: 'eLORETA',
};

export interface SweepResult {
  /** Per ico-3 source, mm. */
  ple: Float64Array;
  sd: Float64Array;
  medianPle: number;
  zeroFraction: number;
  medianSd: number;
  /** Median PLE (mm) for the weakest and strongest third of sources (leadfield norm). */
  plWeak: number;
  plStrong: number;
}

function median(a: ArrayLike<number>): number {
  const s = Float64Array.from(a).sort();
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

/**
 * Noise-free localization of every ico-3 source (1284) with one method: the estimate of a single
 * unit source at each location (its point-spread function), with λ² = 1/9, depth 0.8 (except MNE0).
 */
export function sweep(mesh: SourceMesh, lf: Leadfield, method: SweepMethod): SweepResult {
  const sub = pickSources(lf, mesh.ico3);
  const n = sub.nSrc;
  const pos = new Float64Array(3 * n);
  for (let k = 0; k < n; k++) for (let d = 0; d < 3; d++) pos[3 * k + d] = mesh.pos[3 * mesh.ico3[k] + d];
  const gain = { G: sub.G, nChan: sub.nChan, nSrc: n };
  const inv = makeMinNorm(gain, adHocCov(sub.nChan), method === 'MNE0' ? 'MNE' : method, { lambda2: 1 / 9, depth: method === 'MNE0' ? null : 0.8 });
  const all = Array.from({ length: n }, (_, i) => i);
  const r = resolutionMetrics(inv, gain, pos, all, 'psf');
  const ple = r.ple.map((v) => v * 1000);
  const sd = r.sd.map((v) => v * 1000);
  const gn = gainNorms(sub);
  const order = all.slice().sort((a, b) => gn[a] - gn[b]);
  const third = Math.floor(n / 3);
  return {
    ple,
    sd,
    medianPle: median(ple),
    zeroFraction: ple.filter((v) => v < 1e-6).length / n,
    medianSd: median(sd),
    plWeak: median(order.slice(0, third).map((i) => ple[i])),
    plStrong: median(order.slice(n - third).map((i) => ple[i])),
  };
}
