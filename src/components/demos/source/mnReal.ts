/**
 * The ERP CORE N170 grand average (37 participants, 28 channels) on the fsaverage template:
 * pure computations shared by the minimum-norm and noise-covariance demos and their tests.
 */
import type { ErpcoreAverages } from '../../../lib/data/erpcore';
import { grandAverageNoiseCov, type GaContrast, type N170NoiseCov } from '../../../lib/data/erpcoreSource';
import { makeMinNorm, type LinearInverse, type MinNormMethod } from '../../../lib/dsp/inverse';
import { prettyLabel, type Leadfield, type SourceMesh } from '../../../lib/data/sourceModel';

export const CONTRAST_LABEL: Record<GaContrast, string> = { faces: 'Faces', cars: 'Cars', diff: 'Faces − cars' };

/** Grand average of one contrast, re-referenced to the average of the 28 channels: data[c][t] (µV). */
export function grandAverageData(avg: ErpcoreAverages, contrast: GaContrast): Float64Array[] {
  const nS = avg.meta.subjects.length;
  const nC = avg.meta.channels.length;
  const nT = avg.meta.n_times;
  const out = Array.from({ length: nC }, () => new Float64Array(nT));
  for (let s = 0; s < nS; s++)
    for (let c = 0; c < nC; c++) {
      const f = avg.data[0][s][c];
      const k = avg.data[1][s][c];
      const o = out[c];
      for (let t = 0; t < nT; t++) o[t] += (contrast === 'faces' ? f[t] : contrast === 'cars' ? k[t] : f[t] - k[t]) / nS;
    }
  for (let t = 0; t < nT; t++) {
    let m = 0;
    for (let c = 0; c < nC; c++) m += out[c][t] / nC;
    for (let c = 0; c < nC; c++) out[c][t] -= m;
  }
  return out;
}

/** Inverse operator for the grand average: noise covariance of the grand average (scale × correct). */
export function n170Operator(lf: Leadfield, nc: N170NoiseCov, contrast: GaContrast, method: MinNormMethod, scale = 1): LinearInverse {
  const C = grandAverageNoiseCov(nc, contrast);
  if (scale !== 1) for (let i = 0; i < C.length; i++) C[i] *= scale;
  return makeMinNorm({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, C, method, { lambda2: 1 / 9, depth: 0.8 });
}

export function sampleAt(avg: ErpcoreAverages, ms: number): number {
  return Math.max(0, Math.min(avg.meta.n_times - 1, Math.round((ms / 1000 - avg.meta.tmin) * avg.meta.sfreq)));
}

export function column(data: Float64Array[], t: number): Float64Array {
  return Float64Array.from(data, (r) => r[t]);
}

/** Largest |estimate| over the samples in [fromMs, toMs]. */
export function maxOverTime(inv: LinearInverse, data: Float64Array[], avg: ErpcoreAverages, fromMs: number, toMs: number): number {
  let m = 0;
  for (let t = sampleAt(avg, fromMs); t <= sampleAt(avg, toMs); t++) {
    const e = inv.apply(column(data, t));
    for (let i = 0; i < e.length; i++) m = Math.max(m, Math.abs(e[i]));
  }
  return m;
}

/** Regions (hemisphere + Desikan–Killiany label) holding the most of the strongest `frac` of sources. */
export function topRegions(mesh: SourceMesh, est: ArrayLike<number>, frac = 0.03, k = 3): { name: string; n: number }[] {
  const a = Array.from(est, Math.abs);
  const thr = [...a].sort((x, y) => y - x)[Math.max(0, Math.floor(a.length * frac) - 1)];
  const cnt = new Map<string, number>();
  a.forEach((v, j) => {
    if (v < thr) return;
    const l = mesh.label[j];
    const key = `${mesh.hemi[j] ? 'right' : 'left'} ${l >= 0 ? prettyLabel(mesh.labelNames[l]) : 'medial wall'}`;
    cnt.set(key, (cnt.get(key) ?? 0) + 1);
  });
  return [...cnt.entries()]
    .sort((x, y) => y[1] - x[1])
    .slice(0, k)
    .map(([name, n]) => ({ name, n }));
}
