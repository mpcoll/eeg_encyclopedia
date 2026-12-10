/**
 * React hook: load the template mesh and (optionally) the fixed / free leadfields once per page.
 *   const { mesh, fixed, free, error } = useSourceModel({ fixed: true });
 */
import { useEffect, useState } from 'react';
import { loadLeadfieldFixed, loadLeadfieldFree, loadSourceMesh, type Leadfield, type SourceMesh } from '../../lib/data/sourceModel';

export function useSourceModel(opts: { fixed?: boolean; free?: boolean } = {}) {
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [fixed, setFixed] = useState<Leadfield | null>(null);
  const [free, setFree] = useState<Leadfield | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    const fail = (e: unknown) => live && setError(`Could not load the template brain (${e instanceof Error ? e.message : String(e)}).`);
    loadSourceMesh().then((m) => live && setMesh(m), fail);
    if (opts.fixed) loadLeadfieldFixed().then((l) => live && setFixed(l), fail);
    if (opts.free) loadLeadfieldFree().then((l) => live && setFree(l), fail);
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  return { mesh, fixed, free, error };
}
