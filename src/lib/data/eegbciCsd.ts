/**
 * Loader for public/data/bf_eegbci_csd.{json,bin} (data/scripts/make_beamformer_data.py): the real
 * part of the cross-spectral density of 64 electrodes (µV², average reference) in the alpha/mu
 * (8 to <13 Hz) and beta (13–30 Hz) bands, for rest, left-fist and right-fist windows of the
 * PhysioNet EEG Motor Movement/Imagery recordings (10 participants; execution and imagery runs).
 */
export type CsdTask = 'execution' | 'imagery';
export type CsdWindow = 'rest' | 'left' | 'right';
export type CsdBand = 'alpha' | 'beta';

export interface EegbciCsdMeta {
  dataset: string;
  about: string;
  channels: string[];
  subjects: number[];
  tasks: CsdTask[];
  windows: CsdWindow[];
  bands: Record<CsdBand, [number, number]>;
  n_trials: Record<string, number>;
  scales: number[];
  licence: string;
  attribution: string;
}

export interface EegbciCsd {
  meta: EegbciCsdMeta;
  /** Full symmetric nChan × nChan matrix (row-major). */
  get(subject: number, task: CsdTask, window: CsdWindow, band: CsdBand): Float64Array;
}

let cache: Promise<EegbciCsd> | null = null;

export function loadEegbciCsd(): Promise<EegbciCsd> {
  if (cache) return cache;
  const base = import.meta.env.BASE_URL.replace(/\/$/, '');
  cache = (async () => {
    const res = await fetch(`${base}/data/bf_eegbci_csd.json`);
    if (!res.ok) throw new Error(`Demo data not found (HTTP ${res.status})`);
    const meta: EegbciCsdMeta = await res.json();
    const bin = await fetch(`${base}/data/bf_eegbci_csd.bin`);
    if (!bin.ok) throw new Error(`Demo data not found (HTTP ${bin.status})`);
    const ints = new Int16Array(await bin.arrayBuffer());
    return parseEegbciCsd(meta, ints);
  })();
  cache.catch(() => (cache = null));
  return cache;
}

export function parseEegbciCsd(meta: EegbciCsdMeta, ints: Int16Array): EegbciCsd {
  const n = meta.channels.length;
  const m = (n * (n + 1)) / 2;
  const bands = Object.keys(meta.bands) as CsdBand[];
  const nMat = meta.subjects.length * meta.tasks.length * meta.windows.length * bands.length;
  if (ints.length !== nMat * m) throw new Error('Demo data file has an unexpected size');
  const memo = new Map<number, Float64Array>();
  const get = (subject: number, task: CsdTask, window: CsdWindow, band: CsdBand) => {
    const si = meta.subjects.indexOf(subject);
    const ti = meta.tasks.indexOf(task);
    const wi = meta.windows.indexOf(window);
    const bi = bands.indexOf(band);
    if (si < 0 || ti < 0 || wi < 0 || bi < 0) throw new Error('No such matrix');
    const i = ((si * meta.tasks.length + ti) * meta.windows.length + wi) * bands.length + bi;
    const hit = memo.get(i);
    if (hit) return hit;
    const C = new Float64Array(n * n);
    const sc = meta.scales[i];
    let k = i * m;
    for (let a = 0; a < n; a++)
      for (let b = a; b < n; b++) {
        const v = ints[k++] * sc;
        C[a * n + b] = v;
        C[b * n + a] = v;
      }
    memo.set(i, C);
    return C;
  };
  return { meta, get };
}
