import { useEffect, useState } from 'react';
import { loadHeadModels, type HeadModels } from '../../../lib/data/sourceModel';

/** Load the head-model comparison data once per page. */
export function useHeadModels(): { hm: HeadModels | null; error: string | null } {
  const [hm, setHm] = useState<HeadModels | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    loadHeadModels().then(
      (h) => live && setHm(h),
      (e) => live && setError(String(e)),
    );
    return () => {
      live = false;
    };
  }, []);
  return { hm, error };
}
