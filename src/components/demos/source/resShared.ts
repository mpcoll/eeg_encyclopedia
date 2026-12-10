/**
 * Shared set-up for the resolution-analysis and compare-inverse demos: the template model, the
 * background noise covariance and the inverse operators, built once per montage and cached.
 */
import { loadLeadfieldFixed, loadSourceMesh, pickMontage, type Leadfield, type MontageName, type SourceMesh } from '../../../lib/data/sourceModel';
import { makeLcmv, makeMinNorm, type GainMatrix, type LinearInverse } from '../../../lib/dsp/inverse';
import { brainNoiseCov } from '../../../lib/dsp/inverseCompare';

export type LinMethod = 'MNE0' | 'MNE' | 'dSPM' | 'sLORETA' | 'eLORETA' | 'LCMV' | 'dSPM0' | 'sLORETA0';

export const LIN_LABEL: Record<LinMethod, string> = {
  MNE0: 'MNE, no depth weighting',
  MNE: 'MNE',
  dSPM: 'dSPM',
  sLORETA: 'sLORETA',
  eLORETA: 'eLORETA',
  LCMV: 'LCMV',
  dSPM0: 'dSPM, no depth weighting',
  sLORETA0: 'sLORETA, no depth weighting',
};

export const LIN_SHORT: Record<LinMethod, string> = {
  MNE0: 'MNE (no depth)',
  MNE: 'MNE',
  dSPM: 'dSPM',
  sLORETA: 'sLORETA',
  eLORETA: 'eLORETA',
  LCMV: 'LCMV',
  dSPM0: 'dSPM (no depth)',
  sLORETA0: 'sLORETA (no depth)',
};

export interface Model {
  mesh: SourceMesh;
  lf: Leadfield;
  gain: GainMatrix;
  /** Background noise covariance (µV²): distributed cortical activity plus sensor noise. */
  noiseCov: Float64Array;
}

const modelCache = new Map<string, Promise<Model>>();

export function loadModel(montage: MontageName | string[]): Promise<Model> {
  const key = typeof montage === 'string' ? montage : montage.join(',');
  let p = modelCache.get(key);
  if (!p) {
    p = Promise.all([loadSourceMesh(), loadLeadfieldFixed()]).then(([mesh, lf0]) => {
      const lf = pickMontage(lf0, montage);
      return { mesh, lf, gain: { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, noiseCov: brainNoiseCov(lf) };
    });
    p.catch(() => modelCache.delete(key));
    modelCache.set(key, p);
  }
  return p;
}

/** Data covariance for the resolution analysis of LCMV: the background plus distributed task
 * activity of the same total power (Cd = Cn + n·GGᵀ / tr(GGᵀ)). */
export function taskDataCov(m: Model): Float64Array {
  const n = m.lf.nChan;
  const Cd = brainNoiseCov(m.lf, 1);
  for (let k = 0; k < n * n; k++) Cd[k] += m.noiseCov[k];
  return Cd;
}

const invCache = new WeakMap<Model, Map<LinMethod, LinearInverse>>();

/** Linear operator for the resolution demos (λ² = 1/9, depth 0.8, LCMV reg 0.05). Cached. */
export function linearInverse(m: Model, method: LinMethod): LinearInverse {
  let c = invCache.get(m);
  if (!c) {
    c = new Map();
    invCache.set(m, c);
  }
  let inv = c.get(method);
  if (!inv) {
    if (method === 'LCMV') inv = makeLcmv(m.gain, taskDataCov(m), m.noiseCov);
    else if (method === 'MNE0') inv = makeMinNorm(m.gain, m.noiseCov, 'MNE', { depth: null });
    else if (method === 'dSPM0') inv = makeMinNorm(m.gain, m.noiseCov, 'dSPM', { depth: null });
    else if (method === 'sLORETA0') inv = makeMinNorm(m.gain, m.noiseCov, 'sLORETA', { depth: null });
    else inv = makeMinNorm(m.gain, m.noiseCov, method);
    c.set(method, inv);
  }
  return inv;
}

/** Run `fn` after the browser has painted (so a 'Computing…' message shows first). */
export function afterPaint(fn: () => void): () => void {
  let cancelled = false;
  const id = requestAnimationFrame(() => {
    setTimeout(() => {
      if (!cancelled) fn();
    }, 0);
  });
  return () => {
    cancelled = true;
    cancelAnimationFrame(id);
  };
}

export const mm = (m: number) => `${(1000 * m).toFixed(0)} mm`;

/** Hemisphere-appropriate lateral and medial views for a vertex. */
export function viewsFor(mesh: SourceMesh, v: number): ['lateral-left' | 'lateral-right', 'medial-left' | 'medial-right'] {
  return mesh.hemi[v] ? ['lateral-right', 'medial-right'] : ['lateral-left', 'medial-left'];
}

export function regionName(mesh: SourceMesh, v: number): string {
  const l = mesh.label[v];
  const h = mesh.hemi[v] ? 'right' : 'left';
  if (l < 0) return `${h} medial wall (no cortical label)`;
  return `${h} ${PRETTY[mesh.labelNames[l]] ?? mesh.labelNames[l]}`;
}

const PRETTY: Record<string, string> = {
  bankssts: 'banks of the STS',
  caudalanteriorcingulate: 'caudal anterior cingulate',
  caudalmiddlefrontal: 'caudal middle frontal',
  frontalpole: 'frontal pole',
  inferiorparietal: 'inferior parietal',
  inferiortemporal: 'inferior temporal',
  isthmuscingulate: 'isthmus of the cingulate',
  lateraloccipital: 'lateral occipital',
  lateralorbitofrontal: 'lateral orbitofrontal',
  medialorbitofrontal: 'medial orbitofrontal',
  middletemporal: 'middle temporal',
  parsopercularis: 'pars opercularis',
  parsorbitalis: 'pars orbitalis',
  parstriangularis: 'pars triangularis',
  posteriorcingulate: 'posterior cingulate',
  rostralanteriorcingulate: 'rostral anterior cingulate',
  rostralmiddlefrontal: 'rostral middle frontal',
  superiorfrontal: 'superior frontal',
  superiorparietal: 'superior parietal',
  superiortemporal: 'superior temporal',
  temporalpole: 'temporal pole',
  transversetemporal: 'transverse temporal (Heschl)',
};
