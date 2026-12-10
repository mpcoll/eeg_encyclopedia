/** Loader for the alpha-band connectivity matrices written by data/scripts/make_graph_metrics_data.py. */
import { pairsToMatrix } from '../dsp/graph';

export type GmCondition = 'open' | 'closed';
export type GmMeasure = 'coh' | 'wpli';

export interface GmMeta {
  dataset: string;
  subjects: number[];
  conditions: GmCondition[];
  measures: GmMeasure[];
  channels: string[];
  /** 2-D topomap positions (m), as MNE draws them. */
  pos2d: [number, number][];
  n_epochs: Record<GmCondition, number[]>;
  band_hz: [number, number];
  processing: string;
}

export interface GmData {
  meta: GmMeta;
  n: number;
  /** matrices[condition][measure][subject] = symmetric n × n (row-major), zero diagonal. */
  matrices: Record<GmCondition, Record<GmMeasure, Float64Array[]>>;
  /** Group mean over participants. */
  mean: Record<GmCondition, Record<GmMeasure, Float64Array>>;
}

let cache: Promise<GmData> | null = null;

export function loadGmEegbci(): Promise<GmData> {
  if (cache) return cache;
  const base = import.meta.env.BASE_URL.replace(/\/$/, '');
  cache = (async () => {
    const r = await fetch(`${base}/data/gm_eegbci_alpha.json`);
    if (!r.ok) throw new Error(`Demo data not found (HTTP ${r.status})`);
    const meta: GmMeta = await r.json();
    const b = await fetch(`${base}/data/gm_eegbci_alpha.bin`);
    if (!b.ok) throw new Error(`Demo data not found (HTTP ${b.status})`);
    return decodeGm(meta, await b.arrayBuffer());
  })();
  cache.catch(() => (cache = null));
  return cache;
}

/** Decode the binary file (also used by the tests, which read it from disk). */
export function decodeGm(meta: GmMeta, buf: ArrayBuffer): GmData {
  const ints = new Uint16Array(buf);
  const n = meta.channels.length;
  const np = (n * (n - 1)) / 2;
  const nS = meta.subjects.length;
  const matrices = {} as GmData['matrices'];
  const mean = {} as GmData['mean'];
  let off = 0;
  for (const c of meta.conditions) {
    matrices[c] = {} as Record<GmMeasure, Float64Array[]>;
    mean[c] = {} as Record<GmMeasure, Float64Array>;
    for (const m of meta.measures) {
      const list: Float64Array[] = [];
      const avg = new Float64Array(np);
      for (let s = 0; s < nS; s++) {
        const pairs = new Float64Array(np);
        for (let k = 0; k < np; k++) {
          pairs[k] = ints[off + k] / 65535;
          avg[k] += pairs[k] / nS;
        }
        off += np;
        list.push(pairsToMatrix(pairs, n));
      }
      matrices[c][m] = list;
      mean[c][m] = pairsToMatrix(avg, n);
    }
  }
  if (off !== ints.length) throw new Error('Demo data file has an unexpected size');
  return { meta, n, matrices, mean };
}
