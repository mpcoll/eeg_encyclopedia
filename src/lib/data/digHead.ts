/**
 * Loader for public/data/src_dig_head.json (data/scripts/make_digitization_data.py): the site's 86
 * template electrodes, the fiducials and the fsaverage scalp (thinned), in MNE's head frame, mm.
 * The scalp is derived from FreeSurfer's fsaverage (FreeSurfer licence).
 */
import type { DigHead } from '../dsp/digSim';
import { fitSphere, NearestGrid, type V3 } from '../dsp/digitization';

export interface LoadedHead extends DigHead {
  grid: NearestGrid;
  centre: V3;
  radius: number;
}

let cache: Promise<LoadedHead> | null = null;

export function loadDigHead(): Promise<LoadedHead> {
  if (!cache) {
    const base = import.meta.env.BASE_URL.replace(/\/$/, '');
    cache = fetch(`${base}/data/src_dig_head.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`src_dig_head.json: HTTP ${r.status}`);
        return r.json();
      })
      .then((d: DigHead) => {
        const { centre, radius } = fitSphere(d.pos);
        return { ...d, grid: new NearestGrid(d.scalp, 8), centre, radius };
      });
    cache.catch(() => (cache = null));
  }
  return cache;
}
