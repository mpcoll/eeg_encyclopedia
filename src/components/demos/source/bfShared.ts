/**
 * Shared pieces for the beamformer (BF*) and sparse-method (SB*) demos.
 */
import { useEffect, useState } from 'react';
import { labelVertices, loadLeadfieldFixed, loadSourceMesh, pickMontage, pickSources, type Leadfield, type MontageName, type SourceMesh } from '../../../lib/data/sourceModel';
import type { GainMatrix } from '../../../lib/dsp/inverse';

export interface Model {
  mesh: SourceMesh;
  lf: Leadfield;
  gain: GainMatrix;
}

/** Mesh and fixed leadfield for a montage (average reference), optionally on the ico-3 sources. */
export function useModel(montage: MontageName | string[], ico3 = false): { model: Model | null; error: string | null } {
  const [model, setModel] = useState<Model | null>(null);
  const [error, setError] = useState<string | null>(null);
  const key = Array.isArray(montage) ? montage.join(',') : montage;
  useEffect(() => {
    let alive = true;
    Promise.all([loadSourceMesh(), loadLeadfieldFixed()])
      .then(([mesh, full]) => {
        if (!alive) return;
        let lf = pickMontage(full, montage);
        if (ico3) lf = pickSources(lf, mesh.ico3);
        setModel({ mesh, lf, gain: { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc } });
      })
      .catch((e) => alive && setError(String(e?.message ?? e)));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, ico3]);
  return { model, error };
}

/** The vertex of a Desikan–Killiany label closest to the label's centroid (ico-4 index). */
export function labelCentre(mesh: SourceMesh, label: string, hemi: 'lh' | 'rh', among?: ArrayLike<number>): number {
  let vs = labelVertices(mesh, label, hemi);
  if (among) {
    const ok = new Set(Array.from(among));
    const sub = vs.filter((v) => ok.has(v));
    if (sub.length) vs = sub;
  }
  const c = [0, 0, 0];
  for (const v of vs) for (let k = 0; k < 3; k++) c[k] += mesh.pos[3 * v + k] / vs.length;
  let best = vs[0];
  let bd = Infinity;
  for (const v of vs) {
    const d = (mesh.pos[3 * v] - c[0]) ** 2 + (mesh.pos[3 * v + 1] - c[1]) ** 2 + (mesh.pos[3 * v + 2] - c[2]) ** 2;
    if (d < bd) {
      bd = d;
      best = v;
    }
  }
  return best;
}

/** Index of the largest value. */
export function argmax(x: ArrayLike<number>): number {
  let k = 0;
  for (let i = 1; i < x.length; i++) if (x[i] > x[k]) k = i;
  return k;
}

/** Run an expensive computation after the browser has painted (so a 'Computing…' state shows). */
export function useDeferred<T>(compute: (() => T) | null, deps: unknown[]): { value: T | null; busy: boolean } {
  const [state, setState] = useState<{ value: T | null; busy: boolean }>({ value: null, busy: true });
  useEffect(() => {
    if (!compute) return;
    let alive = true;
    setState((s) => ({ value: s.value, busy: true }));
    const id = window.setTimeout(() => {
      const v = compute();
      if (alive) setState({ value: v, busy: false });
    }, 30);
    return () => {
      alive = false;
      window.clearTimeout(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return state;
}
