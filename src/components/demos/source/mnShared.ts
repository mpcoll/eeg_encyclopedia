/**
 * Shared pieces for the source/minimum-norm and source/noise-covariance demos.
 */
import { useEffect, useState } from 'react';
import { labelVertices, loadLeadfieldFixed, loadSourceMesh, pickMontage, type Leadfield, type MontageName, type SourceMesh } from '../../../lib/data/sourceModel';
import type { MinNormMethod } from '../../../lib/dsp/inverse';

/** MNE's make_ad_hoc_cov default for EEG: 0.2 µV white noise. */
export const AD_HOC_SD = 0.2;

export function adHocCov(n: number, sd = AD_HOC_SD): Float64Array {
  const C = new Float64Array(n * n);
  for (let i = 0; i < n; i++) C[i * n + i] = sd * sd;
  return C;
}

/** The value after it has stopped changing for `ms` (to avoid rebuilding operators while a slider moves). */
export function useDebounced<T>(value: T, ms = 160): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setV(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return v;
}

/** Template mesh plus the fixed leadfield for a montage (average-referenced). */
export function useSourceModel(montage: MontageName | string[]): { mesh: SourceMesh | null; lf: Leadfield | null; error: string } {
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [lf, setLf] = useState<Leadfield | null>(null);
  const [error, setError] = useState('');
  const key = Array.isArray(montage) ? montage.join(',') : montage;
  useEffect(() => {
    let live = true;
    Promise.all([loadSourceMesh(), loadLeadfieldFixed()]).then(
      ([m, l]) => {
        if (!live) return;
        setMesh(m);
        setLf(pickMontage(l, montage));
      },
      (e) => live && setError(String(e?.message ?? e)),
    );
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return { mesh, lf, error };
}

export function gainNorms(lf: Leadfield): Float64Array {
  const out = new Float64Array(lf.nSrc);
  for (let c = 0; c < lf.nChan; c++) {
    const o = c * lf.nSrc;
    for (let j = 0; j < lf.nSrc; j++) out[j] += lf.G[o + j] * lf.G[o + j];
  }
  return out.map(Math.sqrt);
}

export type PresetKey = 'gyral' | 'sulcal' | 'deep' | 'ventral';

export const PRESET_LABELS: Record<PresetKey, string> = {
  gyral: 'Gyral crown',
  sulcal: 'Sulcal wall',
  deep: 'Deep (insula)',
  ventral: 'Underside (fusiform)',
};

/**
 * Four instructive sources in the left hemisphere, picked deterministically from the template:
 *  gyral   the precentral source with the largest leadfield (crown of the gyrus, near the electrodes)
 *  sulcal  the precentral source deepest in the sulcus (largest sulcal depth): the wall of the
 *          central sulcus, tangential to the scalp
 *  deep    the insula source with the smallest leadfield
 *  ventral the fusiform source nearest the middle of the label
 */
export function presetSources(mesh: SourceMesh, lf: Leadfield): Record<PresetKey, number> {
  const gn = gainNorms(lf);
  const pre = labelVertices(mesh, 'precentral', 'lh');
  const ins = labelVertices(mesh, 'insula', 'lh');
  const fus = labelVertices(mesh, 'fusiform', 'lh');
  const argBy = (vs: number[], f: (v: number) => number) => vs.reduce((b, v) => (f(v) > f(b) ? v : b), vs[0]);
  const c = [0, 0, 0];
  for (const v of fus) for (let d = 0; d < 3; d++) c[d] += mesh.pos[3 * v + d] / fus.length;
  return {
    gyral: argBy(pre, (v) => gn[v]),
    sulcal: argBy(pre, (v) => mesh.sulc[v]),
    deep: argBy(ins, (v) => -gn[v]),
    ventral: argBy(fus, (v) => -Math.hypot(mesh.pos[3 * v] - c[0], mesh.pos[3 * v + 1] - c[1], mesh.pos[3 * v + 2] - c[2])),
  };
}

export function absArgmax(x: ArrayLike<number>): number {
  let b = 0;
  for (let i = 1; i < x.length; i++) if (Math.abs(x[i]) > Math.abs(x[b])) b = i;
  return b;
}

export function maxAbs(x: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i]));
  return m;
}

/** Distance between two vertices (mm, white-surface positions, where the leadfield lives). */
export function distMm(mesh: SourceMesh, a: number, b: number): number {
  const p = mesh.pos;
  return 1000 * Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]);
}

export const METHOD_LABEL: Record<MinNormMethod, string> = {
  MNE: 'MNE',
  dSPM: 'dSPM',
  sLORETA: 'sLORETA',
  eLORETA: 'eLORETA',
};

/** What the numbers of each method are. */
export const METHOD_UNIT: Record<MinNormMethod, string> = {
  MNE: 'nA·m',
  dSPM: 'dSPM (noise SDs)',
  sLORETA: 'sLORETA (dimensionless)',
  eLORETA: 'nA·m',
};

export function fmtSig(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return '—';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  return v.toPrecision(digits);
}
