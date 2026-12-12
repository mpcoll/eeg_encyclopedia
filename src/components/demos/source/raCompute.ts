/**
 * The resolution-analysis demos' heavy computations (RAClassicHauk: three PSFs and their metrics;
 * RAMetricMaps: 1284 PSFs or CTFs per method and montage), run in a Web Worker shared by the two
 * demos (ra.worker.ts), which builds the model (leadfield, noise covariance, inverse operators) once.
 * The code is the one the demos ran before, moved here.
 */
import { loadLeadfieldFixed, pickMontage, type MontageName } from '../../../lib/data/sourceModel';
import { exampleVertices, functionMetrics, resolutionFunction, resolutionMaps, type ExampleId, type ResolutionMaps } from '../../../lib/dsp/inverseCompare';
import { linearInverse, loadModel, type LinMethod } from './resShared';

export const HAUK_TRIO: { m: LinMethod; label: string }[] = [
  { m: 'MNE0', label: 'MNE' },
  { m: 'dSPM0', label: 'dSPM' },
  { m: 'sLORETA0', label: 'sLORETA' },
];
export type HaukSrc = 'occipital' | 'central' | 'insula';

let exP: Promise<Record<ExampleId, number>> | null = null;

async function hauk(src: HaukSrc) {
  const model = await loadModel('64');
  exP ??= loadLeadfieldFixed().then((lf0) => exampleVertices(model.mesh, pickMontage(lf0, 'all')));
  const ex = await exP;
  const rows = HAUK_TRIO.map(({ m, label }) => {
    const inv = linearInverse(model, m);
    const f = resolutionFunction(inv, model.gain, ex[src], 'psf');
    const ref = resolutionFunction(inv, model.gain, ex.occipital, 'psf');
    const met = functionMetrics(f, ex[src], model.mesh.pos);
    const metRef = functionMetrics(ref, ex.occipital, model.mesh.pos);
    let mx = 0;
    let pk = 0;
    for (let i = 0; i < f.length; i++)
      if (Math.abs(f[i]) > mx) {
        mx = Math.abs(f[i]);
        pk = i;
      }
    return { m, label, values: f.map((v) => Math.abs(v) / mx), met, relOA: met.oa / metRef.oa, pk };
  });
  return { ex, src, rows };
}

const mapCache = new Map<string, ResolutionMaps>();

async function maps(montage: MontageName, method: LinMethod, fn: 'psf' | 'ctf') {
  const model = await loadModel(montage);
  const key = `${model.lf.nChan}|${method}|${fn}`;
  let r = mapCache.get(key);
  if (!r) {
    r = resolutionMaps(linearInverse(model, method), model.gain, model.mesh.pos, model.mesh.ico3, fn);
    mapCache.set(key, r);
  }
  return { maps: r, montage, method, fn };
}

export type RaRequest = { kind: 'hauk'; src: HaukSrc } | { kind: 'maps'; montage: MontageName; method: LinMethod; fn: 'psf' | 'ctf' };
export type HaukResult = Awaited<ReturnType<typeof hauk>>;
export type MapsResult = Awaited<ReturnType<typeof maps>>;

export function ra(q: RaRequest): Promise<unknown> {
  return q.kind === 'hauk' ? hauk(q.src) : maps(q.montage, q.method, q.fn);
}
