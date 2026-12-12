/**
 * GMVolume's computation: independent sources mixed into 64 electrodes by the leadfield, coherence
 * and wPLI graphs at a given density, and their small-world statistics against degree-preserving
 * random graphs. Takes seconds on a phone, so it runs in a Web Worker (gmVolume.worker.ts), which
 * loads the leadfield once.
 */
import { loadLeadfieldFixed, pickMontage } from '../../../lib/data/sourceModel';
import { averageClustering, degrees, pathStats, rewireDegreePreserving, thresholdDensity, type Adjacency } from '../../../lib/dsp/graph';
import { rng } from '../../../lib/dsp/random';
import { simulateIndependent } from './gmSim';

function summary(A: Adjacency, n: number, seed: number) {
  const C = averageClustering(A, n);
  const ps = pathStats(A, n);
  const r = rng(seed);
  let Cr = 0;
  let Lr = 0;
  let Er = 0;
  const N = 10;
  for (let k = 0; k < N; k++) {
    const R = rewireDegreePreserving(A, n, r, 10);
    Cr += averageClustering(R, n) / N;
    const pr = pathStats(R, n);
    Lr += pr.charPath / N;
    Er += pr.efficiency / N;
  }
  const gamma = C / Cr;
  const lambda = ps.charPath / Lr;
  // Mean distance between connected electrodes on the drawing (0..1 of the head diameter) is shown elsewhere.
  return { C, L: ps.charPath, E: ps.efficiency, Cr, Lr, Er, gamma, lambda, sigma: gamma / lambda };
}

export interface GmVolumeRequest {
  /** The 64 electrodes, in the order of the graph data. */
  channels: string[];
  nSources: number;
  snr: number;
  dens: number;
  seed: number;
}

let montage: { key: string; G: Promise<ReturnType<typeof pickMontage>> } | null = null;
const memo = new Map<string, ReturnType<typeof simulateIndependent>>();

export async function gmVolume(q: GmVolumeRequest) {
  const mkey = q.channels.join(',');
  if (montage?.key !== mkey) montage = { key: mkey, G: loadLeadfieldFixed().then((lf) => pickMontage(lf, q.channels)) };
  const G = await montage.G;
  const key = JSON.stringify([q.channels, q.nSources, q.snr, q.seed]);
  let sim = memo.get(key);
  if (!sim) {
    memo.clear(); // keep one simulation (the density slider reuses it)
    sim = simulateIndependent(G.G, G.nChan, G.nSrc, { nSources: q.nSources, snr: q.snr, seed: q.seed, nSamples: 300 });
    memo.set(key, sim);
  }
  const n = G.nChan;
  const out = (['coh', 'wpli'] as const).map((k) => {
    const A = thresholdDensity(sim[k], n, q.dens);
    return { A, deg: degrees(A, n), s: summary(A, n, 7) };
  });
  return { n, coh: out[0], wpli: out[1] };
}
export type GmVolumeResult = Awaited<ReturnType<typeof gmVolume>>;
