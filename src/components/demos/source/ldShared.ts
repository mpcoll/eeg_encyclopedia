/** Shared, cached computations for the low-density demos (one operator per montage and method). */
import { DEFAULT_MONTAGES, loadLeadfieldFixed, loadSourceMesh, pickMontage, type Leadfield, type MontageName, type SourceMesh } from '../../../lib/data/sourceModel';
import type { GainMatrix, LinearInverse, MinNormMethod } from '../../../lib/dsp/inverse';
import { montageInverse, montageResolution, type MontageResolution } from '../../../lib/dsp/lowDensity';

export const LD_MONTAGES: MontageName[] = ['19', 'erpcore', '32', '64', 'all'];
export const LD_LABELS: Record<MontageName, string> = { '19': '19 (10-20)', erpcore: '30 (ERP CORE)', '32': '32', '64': '64', all: '86 (10-10)' };
export const LD_COUNT: Record<MontageName, number> = Object.fromEntries(LD_MONTAGES.map((m) => [m, DEFAULT_MONTAGES[m].length])) as Record<MontageName, number>;

export type NoiseLevel = 'none' | '10' | '3' | '1';
export const NOISE_SNR: Record<NoiseLevel, number | null> = { none: null, '10': 10, '3': 3, '1': 1 };

let base: Promise<{ mesh: SourceMesh; lf: Leadfield }> | null = null;
export function loadLd() {
  base ??= Promise.all([loadSourceMesh(), loadLeadfieldFixed()]).then(([mesh, lf]) => ({ mesh, lf }));
  return base;
}

const lfs = new Map<MontageName, Leadfield>();
const invs = new Map<string, { gain: GainMatrix; inv: LinearInverse }>();
export function montageOperator(lfAll: Leadfield, montage: MontageName, method: MinNormMethod) {
  let lf = lfs.get(montage);
  if (!lf) {
    lf = pickMontage(lfAll, montage);
    lfs.set(montage, lf);
  }
  const key = `${montage}|${method}`;
  let op = invs.get(key);
  if (!op) {
    op = montageInverse(lf, method);
    invs.set(key, op);
  }
  return { lf, ...op };
}

const results = new Map<string, MontageResolution>();
export function resolutionKey(montage: MontageName, method: MinNormMethod, noise: NoiseLevel) {
  return `${montage}|${method}|${noise}`;
}
export function cachedResolution(key: string) {
  return results.get(key) ?? null;
}

/** Resolution over the 1284 ico-3 sources, cached. */
export async function computeResolution(mesh: SourceMesh, lfAll: Leadfield, montage: MontageName, method: MinNormMethod, noise: NoiseLevel, opts: { onProgress?: (f: number) => void; signal?: { aborted: boolean } } = {}) {
  const key = resolutionKey(montage, method, noise);
  const hit = results.get(key);
  if (hit) return hit;
  const { lf, inv } = montageOperator(lfAll, montage, method);
  const r = await montageResolution(mesh, lf, inv, mesh.ico3, { snr: NOISE_SNR[noise], seed: 1, ...opts });
  if (r) results.set(key, r);
  return r;
}
