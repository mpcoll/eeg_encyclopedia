/**
 * CIArena's computation: six inverse methods on one simulated scenario, scored against the truth.
 * Building the model and running the methods (MxNE, LCMV, eLORETA) takes many seconds on a phone,
 * so this runs in a Web Worker (ciArena.worker.ts), which builds the model and scenarios once.
 * The code is the one the demo ran before, moved here.
 */
import { loadLeadfieldFixed, pickMontage, vertexNeighbors } from '../../../lib/data/sourceModel';
import { makeLcmv } from '../../../lib/dsp/inverse';
import { mxne } from '../../../lib/dsp/sparse';
import { ARENA_MXNE_ALPHA, makeScenarios, runArena, vertexAreas, type ArenaData, type ScenarioId } from '../../../lib/dsp/inverseCompare';
import { linearInverse, loadModel } from './resShared';

export const ARENA_RHO = 0.98;

export interface CiArenaRequest {
  sid: ScenarioId;
  snr: number;
  data: ArenaData;
  seed: number;
}

let base: ReturnType<typeof loadBase> | null = null;

function loadBase() {
  return Promise.all([loadModel('64'), loadLeadfieldFixed()]).then(([m, lf0]) => {
    const sc = makeScenarios(m.mesh, pickMontage(lf0, 'all'));
    sc.correlated.rho = ARENA_RHO;
    return { model: m, scenarios: sc, extra: { areas: vertexAreas(m.mesh), nb: vertexNeighbors(m.mesh) } };
  });
}

export async function ciArena(q: CiArenaRequest) {
  base ??= loadBase();
  const { model, scenarios, extra } = await base;
  const mn = {
    MNE: linearInverse(model, 'MNE'),
    dSPM: linearInverse(model, 'dSPM'),
    sLORETA: linearInverse(model, 'sLORETA'),
    eLORETA: linearInverse(model, 'eLORETA'),
  };
  const results = runArena(
    model.lf,
    model.noiseCov,
    mn,
    scenarios[q.sid],
    q.snr,
    q.data,
    q.seed,
    model.mesh,
    extra.areas,
    extra.nb,
    (g, Cd, Cn) => makeLcmv(g, Cd, Cn),
    (g, Cn, d) => mxne(g, Cn, d, { alpha: ARENA_MXNE_ALPHA }),
  );
  return { scenarios, results };
}
export type CiArenaResult = Awaited<ReturnType<typeof ciArena>>;
