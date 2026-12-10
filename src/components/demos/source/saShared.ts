/**
 * Shared, React-free pieces of the source-space analysis demos (ROIs, connectivity, group
 * statistics): the ERP CORE N170 data prepared for source estimation, operator caching and small
 * simulation helpers.
 */
import { loadErpcoreAverages, type ErpcoreAverages } from '../../../lib/data/erpcore';
import { pickMontage, type Leadfield } from '../../../lib/data/sourceModel';
import { makeMinNorm, type LinearInverse, type MinNormMethod } from '../../../lib/dsp/inverse';
import { gaussian, rng } from '../../../lib/dsp/random';
import type { Complex } from '../../../lib/dsp/sourceAnalysis';

/** Average-reference a channel × time array in place (each time point). */
export function avgRefInPlace(x: Float64Array[]): Float64Array[] {
  const n = x.length;
  const T = x[0].length;
  for (let t = 0; t < T; t++) {
    let m = 0;
    for (let c = 0; c < n; c++) m += x[c][t];
    m /= n;
    for (let c = 0; c < n; c++) x[c][t] -= m;
  }
  return x;
}

export interface N170Source {
  avg: ErpcoreAverages;
  /** MNE channel names (Fp1 …), the 28 scalp channels of the demo files. */
  channels: string[];
  times: Float64Array;
  /** [condition][subject] channel × time, average-referenced over the 28 channels (µV). */
  data: Float64Array[][][];
  /** [condition] grand average, channel × time. */
  grand: Float64Array[][];
  /** Noise covariance of the averages (µV²): the −200…0 ms baseline of every participant's two
   * averages, each channel's baseline mean removed, pooled. */
  noiseCov: Float64Array;
  nBaselineSamples: number;
  /** Measurement window of the N170 (ms), from the authors. */
  window: [number, number];
}

let n170: Promise<N170Source> | null = null;

/** ERP CORE N170 (faces, cars) ready for source estimation; cached. */
export function loadN170Source(): Promise<N170Source> {
  n170 ??= loadErpcoreAverages('n170').then(prepareN170);
  n170.catch(() => (n170 = null));
  return n170;
}

/** Pure part of loadN170Source (exported for tests). */
export function prepareN170(avg: ErpcoreAverages): N170Source {
  {
    const channels = avg.meta.channels_mne;
    const nC = channels.length;
    const data = avg.data.map((cond) => cond.map((subj) => avgRefInPlace(subj.map((r) => Float64Array.from(r)))));
    const T = avg.meta.n_times;
    const grand = data.map((cond) =>
      Array.from({ length: nC }, (_, c) => {
        const g = new Float64Array(T);
        for (const s of cond) for (let t = 0; t < T; t++) g[t] += s[c][t] / cond.length;
        return g;
      }),
    );
    const base = Array.from(avg.times).map((t, i) => [t, i] as const).filter(([t]) => t < 0).map(([, i]) => i);
    const C = new Float64Array(nC * nC);
    let nTot = 0;
    for (const cond of data)
      for (const s of cond) {
        const mean = s.map((r) => base.reduce((a, i) => a + r[i], 0) / base.length);
        for (const i of base) {
          for (let a = 0; a < nC; a++) {
            const xa = s[a][i] - mean[a];
            for (let b = a; b < nC; b++) C[a * nC + b] += xa * (s[b][i] - mean[b]);
          }
        }
        nTot += base.length - 1;
      }
    for (let a = 0; a < nC; a++)
      for (let b = a; b < nC; b++) {
        C[a * nC + b] /= nTot;
        C[b * nC + a] = C[a * nC + b];
      }
    return { avg, channels, times: avg.times, data, grand, noiseCov: C, nBaselineSamples: base.length, window: avg.meta.measurement.window_ms };
  }
}

const opCache = new Map<string, LinearInverse>();

/** Cached minimum-norm operator for a picked leadfield (key must identify lf and cov). */
export function cachedMinNorm(key: string, lf: Leadfield, cov: ArrayLike<number>, method: MinNormMethod, lambda2 = 1 / 9): LinearInverse {
  const k = `${key}|${method}|${lambda2}`;
  let op = opCache.get(k);
  if (!op) {
    op = makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, cov, method, { lambda2 });
    opCache.set(k, op);
  }
  return op;
}

/** Identity noise covariance (white sensor noise, 1 µV²). */
export function identityCov(n: number, sigma2 = 1): Float64Array {
  const C = new Float64Array(n * n);
  for (let i = 0; i < n; i++) C[i * n + i] = sigma2;
  return C;
}

const lfCache = new Map<string, Leadfield>();
/** Cached pickMontage (average reference). */
export function cachedMontage(lf: Leadfield, montage: '19' | '32' | 'erpcore' | '64' | 'all' | string[], key?: string): Leadfield {
  const k = key ?? (Array.isArray(montage) ? montage.join(',') : montage);
  let out = lfCache.get(k);
  if (!out) {
    out = pickMontage(lf, montage);
    lfCache.set(k, out);
  }
  return out;
}

/** Rows of K (sources) applied to channel × time data, only for the requested sources. */
export function applyRows(op: LinearInverse, rows: ArrayLike<number>, data: ArrayLike<number>[]): Float64Array[] {
  const { K, nChan } = op;
  const T = data[0].length;
  return Array.from(rows, (s) => {
    const out = new Float64Array(T);
    for (let c = 0; c < nChan; c++) {
      const k = K[s * nChan + c];
      if (k === 0) continue;
      const d = data[c];
      for (let t = 0; t < T; t++) out[t] += k * d[t];
    }
    return out;
  });
}

/** Gaussian bump time course (nA·m) on a time axis (s). */
export function bump(times: ArrayLike<number>, peak: number, sd: number, amp: number): Float64Array {
  return Float64Array.from(times, (t) => amp * Math.exp(-0.5 * ((t - peak) / sd) ** 2));
}

/** Vertices within `radius` (m) of a centre vertex (Euclidean, source positions), same hemisphere. */
export function patchAround(pos: ArrayLike<number>, hemi: ArrayLike<number>, centre: number, radius: number): number[] {
  const out: number[] = [];
  const n = hemi.length;
  const x = pos[3 * centre];
  const y = pos[3 * centre + 1];
  const z = pos[3 * centre + 2];
  for (let v = 0; v < n; v++) {
    if (hemi[v] !== hemi[centre]) continue;
    if ((pos[3 * v] - x) ** 2 + (pos[3 * v + 1] - y) ** 2 + (pos[3 * v + 2] - z) ** 2 <= radius * radius) out.push(v);
  }
  return out;
}

/**
 * A narrow-band oscillation as an analytic (complex baseband) signal with a slowly varying
 * amplitude: z(t) = a(t) e^{iφ(t)}, φ a random walk (phase diffusion) and log a(t) a smoothed
 * random walk (AR(1)). Sampled at fs; the carrier frequency drops out of every measure used here.
 */
export function oscillator(n: number, seed: number, opts: { phaseStep?: number; envTau?: number; envSd?: number } = {}): Complex {
  const g = gaussian(rng(seed));
  const phaseStep = opts.phaseStep ?? 0.4;
  const a = Math.exp(-1 / (opts.envTau ?? 40));
  const envSd = opts.envSd ?? 0.5;
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  let ph = 2 * Math.PI * g();
  let le = 0;
  for (let t = 0; t < n; t++) {
    ph += phaseStep * g();
    le = a * le + Math.sqrt(1 - a * a) * envSd * g();
    const amp = Math.exp(le);
    re[t] = amp * Math.cos(ph);
    im[t] = amp * Math.sin(ph);
  }
  return { re, im };
}

/**
 * Coloured noise vectors: x = L z with L the Cholesky factor of C (+ a 1e-10·trace/n ridge, as
 * simulateScalp), z standard normal drawn from `gauss`, then the average reference.
 */
export function choleskyRidge(C: ArrayLike<number>, n: number): Float64Array {
  const A = Float64Array.from(C);
  let tr = 0;
  for (let i = 0; i < n; i++) tr += A[i * n + i];
  for (let i = 0; i < n; i++) A[i * n + i] += 1e-10 * (tr / n);
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      L[i * n + j] = i === j ? Math.sqrt(Math.max(s, 0)) : s / (L[j * n + j] || 1);
    }
  return L;
}

export function colouredNoise(L: Float64Array, n: number, gauss: () => number): Float64Array {
  const z = Float64Array.from({ length: n }, () => gauss());
  const x = new Float64Array(n);
  let m = 0;
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let k = 0; k <= i; k++) s += L[i * n + k] * z[k];
    x[i] = s;
    m += s;
  }
  m /= n;
  for (let i = 0; i < n; i++) x[i] -= m;
  return x;
}
