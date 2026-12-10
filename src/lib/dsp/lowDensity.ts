/**
 * Resolution of linear inverse estimates as a function of the electrode montage (page: Low-density
 * EEG and reporting). For each test source (e.g. the 1284 ico-3 vertices of the fsaverage source
 * space) the scalp map of a unit source, optionally plus white sensor noise, is inverted with the
 * montage's own operator; we record where the estimate peaks (localization error, and whether the
 * peak falls in the source's own Desikan–Killiany label and lobe) and how far its noise-free version
 * spreads (spatial dispersion of the point-spread function).
 */
import { makeMinNorm, psf, spatialDispersion, type GainMatrix, type LinearInverse, type MinNormMethod } from './inverse';
import { gaussian, rng } from './random';
import type { Leadfield, SourceMesh } from '../data/sourceModel';

/** Lobes of the Desikan–Killiany labels (cingulate and insula kept apart, as is common). */
export const LOBE_OF: Record<string, string> = {
  superiorfrontal: 'frontal', rostralmiddlefrontal: 'frontal', caudalmiddlefrontal: 'frontal', parsopercularis: 'frontal',
  parstriangularis: 'frontal', parsorbitalis: 'frontal', lateralorbitofrontal: 'frontal', medialorbitofrontal: 'frontal',
  precentral: 'frontal', paracentral: 'frontal', frontalpole: 'frontal',
  superiorparietal: 'parietal', inferiorparietal: 'parietal', supramarginal: 'parietal', postcentral: 'parietal', precuneus: 'parietal',
  superiortemporal: 'temporal', middletemporal: 'temporal', inferiortemporal: 'temporal', bankssts: 'temporal', fusiform: 'temporal',
  transversetemporal: 'temporal', entorhinal: 'temporal', temporalpole: 'temporal', parahippocampal: 'temporal',
  lateraloccipital: 'occipital', lingual: 'occipital', cuneus: 'occipital', pericalcarine: 'occipital',
  rostralanteriorcingulate: 'cingulate', caudalanteriorcingulate: 'cingulate', posteriorcingulate: 'cingulate', isthmuscingulate: 'cingulate',
  insula: 'insula',
};

/** Readable names of the Desikan–Killiany labels. */
export function labelTitle(name: string): string {
  const special: Record<string, string> = {
    bankssts: 'banks of the superior temporal sulcus', parsopercularis: 'pars opercularis', parstriangularis: 'pars triangularis',
    parsorbitalis: 'pars orbitalis', frontalpole: 'frontal pole', temporalpole: 'temporal pole',
  };
  if (special[name]) return special[name];
  return name
    .replace(/(rostral|caudal|lateral|medial|superior|inferior|middle|posterior|anterior|transverse|isthmus)/g, '$1 ')
    .replace(/(frontal|temporal|parietal|occipital|orbito)/g, '$1 ')
    .replace(/orbito frontal/, 'orbitofrontal')
    .replace(/\s+/g, ' ')
    .trim();
}

export function lobeOfVertex(mesh: SourceMesh, v: number): string | null {
  const l = mesh.label[v];
  return l < 0 ? null : LOBE_OF[mesh.labelNames[l]] ?? null;
}

export interface MontageResolution {
  /** Peak localization error (m) per test source, with noise if snr is given. */
  ple: Float32Array;
  /** Spatial dispersion (m) of the noise-free point-spread function. */
  sd: Float32Array;
  /** Peak vertex (ico-4) per test source. */
  peak: Int32Array;
  /** 1 if the peak is in the source's own label / lobe / hemisphere, else 0. */
  sameLabel: Uint8Array;
  sameLobe: Uint8Array;
  sameHemi: Uint8Array;
}

/** White noise for test source k: the same numbers for every montage with the same channels. */
function noiseVector(nChan: number, seed: number, k: number): Float64Array {
  const g = gaussian(rng(seed * 100003 + k));
  const out = new Float64Array(nChan);
  let mean = 0;
  for (let c = 0; c < nChan; c++) {
    out[c] = g();
    mean += out[c];
  }
  mean /= nChan;
  for (let c = 0; c < nChan; c++) out[c] -= mean; // average-referenced, like the data
  return out;
}

/** Inverse operator for a montage: identity noise covariance, λ² = 1/9, depth 0.8 (not eLORETA). */
export function montageInverse(lf: Leadfield, method: MinNormMethod): { gain: GainMatrix; inv: LinearInverse } {
  const gain = { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc };
  const n = lf.nChan;
  const C = new Float64Array(n * n);
  for (let i = 0; i < n; i++) C[i * n + i] = 1;
  return { gain, inv: makeMinNorm(gain, C, method, { lambda2: 1 / 9 }) };
}

/**
 * Resolution over a set of test sources. `snr` is the ratio of the RMS of the source's scalp map
 * (over electrodes) to the RMS of the noise per electrode (null = noise-free). Computed in chunks
 * so the page stays responsive; resolves to null if `signal.aborted` becomes true.
 */
export async function montageResolution(
  mesh: SourceMesh,
  lf: Leadfield,
  inv: LinearInverse,
  sources: ArrayLike<number>,
  opts: { snr?: number | null; seed?: number; chunk?: number; onProgress?: (f: number) => void; signal?: { aborted: boolean } } = {},
): Promise<MontageResolution | null> {
  const nS = sources.length;
  const n = lf.nChan;
  const gain = { G: lf.G, nChan: n, nSrc: lf.nSrc };
  const out: MontageResolution = {
    ple: new Float32Array(nS), sd: new Float32Array(nS), peak: new Int32Array(nS),
    sameLabel: new Uint8Array(nS), sameLobe: new Uint8Array(nS), sameHemi: new Uint8Array(nS),
  };
  const pos = mesh.pos;
  const chunk = opts.chunk ?? 48;
  const x = new Float64Array(n);
  for (let k0 = 0; k0 < nS; k0 += chunk) {
    if (opts.signal?.aborted) return null;
    const k1 = Math.min(nS, k0 + chunk);
    for (let k = k0; k < k1; k++) {
      const j = sources[k];
      const f0 = psf(inv, gain, j);
      out.sd[k] = spatialDispersion(f0, j, pos);
      let f = f0;
      if (opts.snr) {
        let ss = 0;
        for (let c = 0; c < n; c++) {
          x[c] = lf.G[c * lf.nSrc + j];
          ss += x[c] * x[c];
        }
        const sigma = Math.sqrt(ss / n) / opts.snr;
        const e = noiseVector(n, opts.seed ?? 1, j);
        for (let c = 0; c < n; c++) x[c] += sigma * e[c];
        f = inv.apply(x);
      }
      let best = -1;
      let p = 0;
      for (let i = 0; i < f.length; i++) {
        const a = Math.abs(f[i]);
        if (a > best) {
          best = a;
          p = i;
        }
      }
      out.peak[k] = p;
      out.ple[k] = Math.hypot(pos[3 * p] - pos[3 * j], pos[3 * p + 1] - pos[3 * j + 1], pos[3 * p + 2] - pos[3 * j + 2]);
      out.sameHemi[k] = mesh.hemi[p] === mesh.hemi[j] ? 1 : 0;
      out.sameLabel[k] = mesh.label[j] >= 0 && mesh.label[p] === mesh.label[j] && out.sameHemi[k] ? 1 : 0;
      const lj = lobeOfVertex(mesh, j);
      out.sameLobe[k] = lj !== null && lobeOfVertex(mesh, p) === lj && out.sameHemi[k] ? 1 : 0;
    }
    opts.onProgress?.(k1 / nS);
    await new Promise((r) => setTimeout(r, 0));
  }
  return out;
}

export interface ResolutionSummary {
  medianPle: number;
  medianSd: number;
  pctLabel: number;
  pctLobe: number;
  pctHemi: number;
  /** Number of test sources that are in a label (the medial wall is excluded from the %). */
  nLabelled: number;
}

export function summarize(mesh: SourceMesh, sources: ArrayLike<number>, r: MontageResolution): ResolutionSummary {
  const med = (a: Float32Array) => {
    const s = Float64Array.from(a).sort();
    const m = s.length;
    return m % 2 ? s[(m - 1) / 2] : 0.5 * (s[m / 2 - 1] + s[m / 2]);
  };
  let nl = 0;
  let lab = 0;
  let lob = 0;
  let hem = 0;
  for (let k = 0; k < sources.length; k++) {
    hem += r.sameHemi[k];
    if (mesh.label[sources[k]] < 0) continue;
    nl++;
    lab += r.sameLabel[k];
    lob += r.sameLobe[k];
  }
  return {
    medianPle: med(r.ple), medianSd: med(r.sd),
    pctLabel: (100 * lab) / nl, pctLobe: (100 * lob) / nl, pctHemi: (100 * hem) / sources.length, nLabelled: nl,
  };
}

/** Labels covered by the vertices where |estimate| ≥ frac × max, as fractions of that area. */
export function labelsCovered(mesh: SourceMesh, est: ArrayLike<number>, frac = 0.5): { name: string; hemi: 'left' | 'right'; share: number }[] {
  let m = 0;
  for (let i = 0; i < est.length; i++) m = Math.max(m, Math.abs(est[i]));
  const counts = new Map<string, number>();
  let tot = 0;
  for (let i = 0; i < est.length; i++) {
    if (Math.abs(est[i]) < frac * m) continue;
    const l = mesh.label[i];
    const key = `${l < 0 ? 'medial wall' : mesh.labelNames[l]}|${mesh.hemi[i] ? 'right' : 'left'}`;
    counts.set(key, (counts.get(key) ?? 0) + 1);
    tot++;
  }
  return [...counts.entries()]
    .map(([k, c]) => {
      const [name, hemi] = k.split('|');
      return { name, hemi: hemi as 'left' | 'right', share: c / tot };
    })
    .sort((a, b) => b.share - a.share);
}
