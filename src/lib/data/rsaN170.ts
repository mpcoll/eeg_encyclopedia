/**
 * ERP CORE N170 data for the RSA page (made by data/scripts/make_rsa_data.py):
 * - rsa_n170: per participant, the average of each of the four categories (faces, cars,
 *   scrambled faces, scrambled cars) in two folds (first and second showing of each image),
 *   28 channels, 128 Hz, -101.6..398.4 ms, plus each participant's noise covariance.
 * - rsa_n170_images: image-level (160 x 160) crossnobis RDM summaries computed offline.
 * Licence CC BY-SA 4.0 (ERP CORE by Emily S. Kappenman and Steven J. Luck).
 */

export interface RsaN170Meta {
  subjects: number[];
  categories: string[];
  channels: string[];
  sfreq: number;
  tmin: number;
  n_times: number;
  scale_uv: number;
  cov_offset: number;
  trial_counts: number[][][];
}

export interface RsaN170Subject {
  subject: number;
  /** folds[f][category][time] = Float64Array(nChan), µV */
  folds: Float64Array[][][];
  /** Noise covariance, nChan × nChan row-major, µV² */
  cov: Float64Array;
  counts: number[][];
}

export interface RsaN170 {
  meta: RsaN170Meta;
  times: number[];
  nChan: number;
  subjects: RsaN170Subject[];
}

export interface RsaImagesMeta {
  windows_ms: [number, number][];
  models: string[];
  n_images: number[];
  subjects: number[];
  tmin: number;
  sfreq: number;
  n_times: number;
  blocks: Record<string, { offset: number; shape: number[] }>;
}

export interface RsaImages {
  meta: RsaImagesMeta;
  times: number[];
  /** windows × 12720 (upper triangle of the 160 × 160 participant-average RDM) */
  groupRdm: Float32Array[];
  /** [subject][time] */
  exemplar: Float32Array[];
  category: Float32Array[];
  /** [subject][time][model] */
  modelTau: Float32Array[][];
  /** [time] = [lower, upper] */
  ceiling: [number, number][];
}

const base = () => import.meta.env.BASE_URL.replace(/\/$/, '');

async function fetchPair(name: string): Promise<[unknown, ArrayBuffer]> {
  const m = await fetch(`${base()}/data/${name}.json`);
  if (!m.ok) throw new Error(`Demo data not found (HTTP ${m.status})`);
  const b = await fetch(`${base()}/data/${name}.bin`);
  if (!b.ok) throw new Error(`Demo data not found (HTTP ${b.status})`);
  return [await m.json(), await b.arrayBuffer()];
}

export function decodeRsaN170(meta: RsaN170Meta, buf: ArrayBuffer): RsaN170 {
  const S = meta.subjects.length;
  const C = meta.channels.length;
  const T = meta.n_times;
  const K = meta.categories.length;
  const ints = new Int16Array(buf, 0, S * 2 * K * C * T);
  const covs = new Float32Array(buf, meta.cov_offset, S * C * C);
  const subjects: RsaN170Subject[] = meta.subjects.map((subject, s) => {
    const folds: Float64Array[][][] = [];
    for (let f = 0; f < 2; f++) {
      const cats: Float64Array[][] = [];
      for (let k = 0; k < K; k++) {
        const o = (((s * 2 + f) * K + k) * C) * T;
        const perTime: Float64Array[] = [];
        for (let t = 0; t < T; t++) {
          const v = new Float64Array(C);
          for (let c = 0; c < C; c++) v[c] = ints[o + c * T + t] * meta.scale_uv;
          perTime.push(v);
        }
        cats.push(perTime);
      }
      folds.push(cats);
    }
    return { subject, folds, cov: Float64Array.from(covs.subarray(s * C * C, (s + 1) * C * C)), counts: meta.trial_counts[s] };
  });
  const times = Array.from({ length: T }, (_, t) => meta.tmin + t / meta.sfreq);
  return { meta, times, nChan: C, subjects };
}

export function decodeRsaImages(meta: RsaImagesMeta, buf: ArrayBuffer): RsaImages {
  const get = (k: string) => {
    const b = meta.blocks[k];
    const n = b.shape.reduce((a, c) => a * c, 1);
    return { a: new Float32Array(buf, b.offset, n), shape: b.shape };
  };
  const rows = (k: string) => {
    const { a, shape } = get(k);
    const w = shape.slice(1).reduce((x, y) => x * y, 1);
    return Array.from({ length: shape[0] }, (_, i) => a.subarray(i * w, (i + 1) * w));
  };
  const T = meta.n_times;
  const mt = get('model_tau_a');
  const M = mt.shape[2];
  const modelTau = Array.from({ length: mt.shape[0] }, (_, s) => Array.from({ length: T }, (_, t) => mt.a.subarray((s * T + t) * M, (s * T + t + 1) * M)));
  const ceil = get('ceiling_tau_a').a;
  return {
    meta,
    times: Array.from({ length: T }, (_, t) => meta.tmin + t / meta.sfreq),
    groupRdm: rows('group_rdm_windows'),
    exemplar: rows('exemplar'),
    category: rows('category'),
    modelTau,
    ceiling: Array.from({ length: T }, (_, t) => [ceil[2 * t], ceil[2 * t + 1]] as [number, number]),
  };
}

let cache: Promise<RsaN170> | null = null;
let cacheImg: Promise<RsaImages> | null = null;

export function loadRsaN170(): Promise<RsaN170> {
  if (!cache) cache = fetchPair('rsa_n170').then(([m, b]) => decodeRsaN170(m as RsaN170Meta, b));
  return cache;
}

export function loadRsaImages(): Promise<RsaImages> {
  if (!cacheImg) cacheImg = fetchPair('rsa_n170_images').then(([m, b]) => decodeRsaImages(m as RsaImagesMeta, b));
  return cacheImg;
}
