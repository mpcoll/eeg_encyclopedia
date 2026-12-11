/**
 * Loaders for the decoding pages' real data (data/scripts/make_decoding_data.py; ERP CORE, CC BY-SA 4.0).
 *
 * loadN170Live(): all non-flagged faces and cars trials of a few participants, 28 channels, 50 Hz,
 *   −99 to 601 ms, for decoding in the browser (decoding.ts EpochArray, µV).
 * loadDecodingGroup(): per-participant results of the same decoder for every included participant,
 *   N170 (faces vs cars) and P3 (rare vs frequent): sliding AUC and temporal generalization matrices
 *   (stored as uint16, resolution 1.5e-5) and, for N170, the group-mean unit-norm weights and
 *   activation patterns of decoders fitted on all trials.
 */
import type { EpochArray } from '../dsp/decoding';

export interface LiveSubject {
  subject: number;
  ep: EpochArray;
  /** 1 = faces, 0 = cars */
  y: Uint8Array;
}

export interface N170Live {
  channels: string[];
  sfreq: number;
  timesMs: number[];
  subjects: LiveSubject[];
  meta: Record<string, unknown>;
}

export interface GroupParadigm {
  labels: [string, string];
  timesMs: number[];
  nTimes: number;
  subjects: number[];
  nTrials: [number, number][];
  /** [subject] → Float64Array(nTimes) AUC */
  sliding: Float64Array[];
  /** [subject] → Float64Array(T*T) AUC, [train][test] */
  gen: Float64Array[];
  /** N170 only: group means, Float32Array(nTimes*nChan) [time][channel] */
  weights?: Float32Array;
  /** µV */
  patterns?: Float32Array;
}

export interface DecodingGroup {
  channels: string[];
  sfreq: number;
  N170: GroupParadigm;
  P3: GroupParadigm;
}

const base = () => import.meta.env.BASE_URL.replace(/\/$/, '');

async function fetchPair(name: string): Promise<[any, ArrayBuffer]> {
  const [m, b] = await Promise.all([fetch(`${base()}/data/${name}.json`), fetch(`${base()}/data/${name}.bin`)]);
  if (!m.ok || !b.ok) throw new Error(`Could not load ${name}`);
  return [await m.json(), await b.arrayBuffer()];
}

export function decodeN170Live(meta: any, buf: ArrayBuffer): N170Live {
  const nChan = meta.channels.length;
  const nTimes = meta.n_times;
  const subjects = (meta.subjects as any[]).map((s) => {
    const n = s.n_trials;
    const ints = new Int16Array(buf, s.offset, n * nChan * nTimes);
    const data = new Float64Array(ints.length);
    for (let i = 0; i < ints.length; i++) data[i] = ints[i] * s.scale_uv;
    return { subject: s.subject, ep: { data, nTrials: n, nChan, nTimes }, y: Uint8Array.from(s.y) };
  });
  return { channels: meta.channels, sfreq: meta.sfreq, timesMs: meta.times_ms, subjects, meta };
}

export function decodeDecodingGroup(meta: any, buf: ArrayBuffer): DecodingGroup {
  const nChan = meta.channels.length;
  const out: any = { channels: meta.channels, sfreq: meta.sfreq };
  for (const key of ['N170', 'P3']) {
    const e = meta.paradigms[key];
    const T = e.n_times;
    const S = e.subjects.length;
    const block = (offset: number, len: number) =>
      Array.from({ length: S }, (_, i) => {
        const u = new Uint16Array(buf.slice(offset + i * len * 2, offset + (i + 1) * len * 2));
        return Float64Array.from(u, (v) => v / 65535);
      });
    const f32 = (offset: number) => new Float32Array(buf.slice(offset, offset + T * nChan * 4));
    out[key] = {
      labels: e.labels,
      timesMs: e.times_ms,
      nTimes: T,
      subjects: e.subjects,
      nTrials: e.n_trials,
      sliding: block(e.offset_sliding, T),
      gen: block(e.offset_gen, T * T),
      weights: e.offset_weights !== undefined ? f32(e.offset_weights) : undefined,
      patterns: e.offset_patterns !== undefined ? f32(e.offset_patterns) : undefined,
    } satisfies GroupParadigm;
  }
  return out as DecodingGroup;
}

let liveP: Promise<N170Live> | null = null;
let groupP: Promise<DecodingGroup> | null = null;

export function loadN170Live(): Promise<N170Live> {
  if (!liveP) liveP = fetchPair('mv_n170_live').then(([m, b]) => decodeN170Live(m, b));
  return liveP;
}

export function loadDecodingGroup(): Promise<DecodingGroup> {
  if (!groupP) groupP = fetchPair('mv_group').then(([m, b]) => decodeDecodingGroup(m, b));
  return groupP;
}
