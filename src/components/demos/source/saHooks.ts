/** React hooks shared by the source-space analysis demos (ROIs, connectivity, group statistics). */
import { useEffect, useState } from 'react';
import { loadLeadfieldFixed, loadSourceMesh, type Leadfield, type SourceMesh } from '../../../lib/data/sourceModel';
import { loadN170Source, type N170Source } from './saShared';

/** The template mesh and the reference-free fixed leadfield (null until loaded). */
export function useTemplate(): { mesh: SourceMesh | null; lf: Leadfield | null; error: string | null } {
  const [state, setState] = useState<{ mesh: SourceMesh | null; lf: Leadfield | null; error: string | null }>({ mesh: null, lf: null, error: null });
  useEffect(() => {
    let alive = true;
    Promise.all([loadSourceMesh(), loadLeadfieldFixed()])
      .then(([mesh, lf]) => alive && setState({ mesh, lf, error: null }))
      .catch((e: Error) => alive && setState({ mesh: null, lf: null, error: e.message }));
    return () => {
      alive = false;
    };
  }, []);
  return state;
}

/** ERP CORE N170 prepared for source estimation (null until loaded). */
export function useN170(): { n170: N170Source | null; error: string | null } {
  const [state, setState] = useState<{ n170: N170Source | null; error: string | null }>({ n170: null, error: null });
  useEffect(() => {
    let alive = true;
    loadN170Source()
      .then((n170) => alive && setState({ n170, error: null }))
      .catch((e: Error) => alive && setState({ n170: null, error: e.message }));
    return () => {
      alive = false;
    };
  }, []);
  return state;
}

/** Defers heavy work until after the first paint (hydration guard). */
export function useReady(): boolean {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  return ready;
}
