/**
 * The computations of the bad-channels page's real-data demos (BCDetector, BCClassicPREP,
 * BCInterpolation, BCBridging) on 150 s of raw ERP CORE data: filtering, PREP-style metrics, the
 * robust reference, spline interpolation of every channel, electrical distances. Each takes seconds
 * on a phone, so they run in a Web Worker (bc.worker.ts), shared by the four demos, which loads the
 * data and keeps the intermediate results between requests. The code is the one the demos ran before, moved here.
 */
import { loadErpcoreRaw, type ErpcoreRaw } from '../../../lib/data/erpcoreRaw';
import { bandpass, bridgedPairs, corr, edLocalMinimum, electricalDistance } from '../../../lib/dsp/badChannels';
import { welch } from '../../../lib/dsp/spectrum';
import { rng, gaussian } from '../../../lib/dsp/random';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';
import { metricsOf, nearest, predictability, prepFilter, PRED_WIN_S, refSignal, robustReference, scalpOf, subtract, type RefMode, type Scalp } from './bcReal';
import { splineMatrix } from '../erp/ecTopo';

export type Who = 'badchan' | 'typical';

/** What the demos draw about the montage. */
export interface ScalpInfo {
  names: string[];
  u: Vec3[];
  fs: number;
}
const info = (s: Scalp): ScalpInfo => ({ names: s.names, u: s.u, fs: s.fs });

const memo = new Map<string, unknown>();
function cached<T>(key: string, f: () => T): T {
  if (!memo.has(key)) memo.set(key, f());
  return memo.get(key) as T;
}

/* ---------- BCDetector ---------- */

async function detBase(who: Who) {
  const raw = await loadErpcoreRaw(who);
  return cached(`det/${who}`, () => {
    const s = scalpOf(raw);
    return { raw, s, ...prepFilter(s) };
  });
}

async function detRef(who: Who, ref: RefMode) {
  const base = await detBase(who);
  return cached(`det/${who}/${ref}`, () => {
    const { s, hp, lp } = base;
    return { base, H: subtract(hp, refSignal(hp, s.names, ref)), L: subtract(lp, refSignal(lp, s.names, ref)) };
  });
}

/** Deviation, HF-noise and correlation metrics, with what the demo draws about the recording. */
async function detMetrics(who: Who, ref: RefMode, corrThr: number) {
  const r = await detRef(who, ref);
  const { s, raw } = r.base;
  const metrics = cached(`det/${who}/${ref}/${corrThr}`, () => metricsOf(r.H, r.L, s.fs, corrThr));
  return { ...info(s), authors: raw.meta.authors_interpolated ?? [], metrics };
}

/** Predictability, excluding as predictors the channels already flagged by the other criteria. */
async function detPred(who: Who, ref: RefMode, exclude: boolean[]) {
  const r = await detRef(who, ref);
  const s = r.base.s;
  return cached(`det/${who}/${ref}/pred/${exclude.map(Number).join('')}`, () => predictability(r.L, s.ui, Math.round(PRED_WIN_S * s.fs), 0.75, exclude));
}

/** The high-passed, re-referenced traces between samples i0 and i1. */
async function detTraces(who: Who, ref: RefMode, i0: number, i1: number) {
  const r = await detRef(who, ref);
  return { times: r.base.s.times.slice(i0, i1), H: r.H.map((c) => c.slice(i0, i1)) };
}

/* ---------- BCClassicPREP ---------- */

export const PREP_EXTRA = ['none', 'Pz', 'O2', 'Fz'] as const;
export type PrepExtra = (typeof PREP_EXTRA)[number];
export type PrepWhich = 'detect' | 'authors';

/** Intermittent noise: 2 s bursts of broadband noise every 10 s (µV, RMS during a burst = amp). */
export function burstNoise(n: number, fs: number, amp: number, seed = 5): Float64Array {
  const g = gaussian(rng(seed));
  const y = new Float64Array(n);
  for (let t = 0; t < n; t++) if ((t / fs) % 10 < 2) y[t] = amp * g();
  return y;
}

function lineRms(x: Float64Array, fs: number): number {
  const y = bandpass(x, fs, 57, 58, 62, 63);
  let s = 0;
  for (let t = 0; t < y.length; t++) s += y[t] * y[t];
  return Math.sqrt(s / y.length);
}

async function prep(extra: PrepExtra, amp: number, which: PrepWhich) {
  // The same filtered recording as BCDetector's (one worker serves the page's demos).
  const base = await detBase('badchan');
  const raw: ErpcoreRaw = base.raw;
  const { s } = base;
  let { hp, lp } = base;
  if (extra !== 'none') {
    const e = s.names.indexOf(extra);
    const noise = burstNoise(hp[0].length, s.fs, amp);
    hp = hp.slice();
    lp = lp.slice();
    hp[e] = Float64Array.from(hp[e], (v, t) => v + noise[t]);
    // the low-passed copy gets the noise below 50 Hz
    const nl = bandpass(noise, s.fs, 0, 0, 45, 50);
    lp[e] = Float64Array.from(lp[e], (v, t) => v + nl[t]);
  }
  const n = hp[0].length;
  const avg = new Float64Array(n);
  for (const c of hp) for (let t = 0; t < n; t++) avg[t] += c[t] / hp.length;
  const authors = (raw.meta.authors_interpolated ?? []).map((c) => c.replace('FP', 'Fp'));
  const fixed = which === 'authors' ? s.names.map((nm) => authors.includes(nm) || nm === extra) : undefined;
  const rob = robustReference(hp, lp, s.ui, s.fs, undefined, fixed);
  const A = subtract(hp, avg);
  const R = subtract(hp, rob.ref);
  // The spectra of every channel (the demo shows the one clicked on).
  const nfft = 2 * s.fs;
  const spec = (x: Float64Array) => welch(x, s.fs, { nFft: nfft, nPerSeg: nfft, nOverlap: nfft / 2, window: 'hann' });
  const pa = A.map(spec);
  const pr = R.map(spec);
  return {
    ...info(s),
    rob: { bad: rob.bad, passes: rob.passes },
    r: corr(avg, rob.ref),
    lineA: A.map((c) => lineRms(c, s.fs)),
    lineR: R.map((c) => lineRms(c, s.fs)),
    freqs: pa[0].freqs,
    psdA: pa.map((p) => p.psd),
    psdR: pr.map((p) => p.psd),
  };
}

/* ---------- BCInterpolation ---------- */

export interface InterpResult {
  r: number;
  /** RMS(interpolated − recorded) / RMS(recorded). */
  relErr: number;
  est: Float64Array;
  truth: Float64Array;
  removed: number[];
}

/**
 * Interpolate channel i from all channels except i and its k nearest neighbours. Both signals are
 * referenced to the average of the channels kept (the reference cancels in the error itself).
 */
export function interpOne(x: Float64Array[], s: Scalp, i: number, k: number): InterpResult {
  const removed = nearest(s.ui, i, k);
  const out = new Set([i, ...removed]);
  const keep = x.map((_, j) => j).filter((j) => !out.has(j));
  const w = splineMatrix(keep.map((j) => s.ui[j]), [s.ui[i]])[0]!;
  const n = x[0].length;
  const ref = new Float64Array(n);
  const est = new Float64Array(n);
  keep.forEach((j, q) => {
    const xj = x[j];
    for (let t = 0; t < n; t++) {
      ref[t] += xj[t] / keep.length;
      est[t] += w[q] * xj[t];
    }
  });
  const truth = new Float64Array(n);
  let se = 0;
  let st = 0;
  for (let t = 0; t < n; t++) {
    truth[t] = x[i][t] - ref[t];
    est[t] -= ref[t];
    se += (est[t] - truth[t]) ** 2;
    st += truth[t] ** 2;
  }
  return { r: corr(est, truth), relErr: Math.sqrt(se / st), est, truth, removed };
}

/** Every channel interpolated with k neighbours removed: r, error and removed channels of each, and the traces of `target` between i0 and i1. */
async function interp(k: number, target: string, win: [number, number]) {
  const raw = await loadErpcoreRaw('typical');
  const base = cached('interp', () => {
    const s = scalpOf(raw);
    return { s, x: s.x.map((c) => bandpass(c, s.fs, 0, 1, 40, 50)) };
  });
  const { s } = base;
  const all = cached(`interp/${k}`, () => s.names.map((_, i) => interpOne(base.x, s, i, k)));
  const ti = s.names.indexOf(target);
  const i0 = Math.round(win[0] * s.fs);
  const i1 = Math.round(win[1] * s.fs);
  return {
    ...info(s),
    k,
    target,
    all: all.map(({ r, relErr, removed }) => ({ r, relErr, removed })),
    times: s.times.slice(i0, i1),
    truth: all[ti].truth.slice(i0, i1),
    est: all[ti].est.slice(i0, i1),
  };
}

/* ---------- BCBridging ---------- */

export const BRIDGE_LM_CUTOFF = 16;
const BRIDGE_EPOCH_S = 2;
export const BRIDGE_XMAX = 30;

async function bridge(pair: string, mixPct: number) {
  const raw = await loadErpcoreRaw('typical');
  const base = cached('bridge', () => {
    const s = scalpOf(raw);
    return { s, x: s.x.map((c) => bandpass(c, s.fs, 0.01, 0.5, 30, 37.5)) };
  });
  const { s, x } = base;
  const [na, nb] = pair.split('-');
  const a = s.names.indexOf(na);
  const b = s.names.indexOf(nb);
  // A bridge shorts the two electrodes: each records a mixture of both sites.
  const k = mixPct / 200;
  const y = x.slice();
  y[a] = Float64Array.from(x[a], (v, t) => (1 - k) * v + k * x[b][t]);
  y[b] = Float64Array.from(x[b], (v, t) => (1 - k) * v + k * x[a][t]);
  const ed = electricalDistance(y, Math.round(BRIDGE_EPOCH_S * s.fs));
  const lm = edLocalMinimum(ed, BRIDGE_LM_CUTOFF);
  const bridged = lm ? bridgedPairs(ed, lm.threshold) : [];
  const pairEd = ed.map((m) => m[Math.min(a, b)][Math.max(a, b)]).sort((p, q) => p - q);
  // Histogram of all ED values (pairs × epochs) up to XMAX.
  const bin = 0.5;
  const nb2 = BRIDGE_XMAX / bin;
  const hist = new Float64Array(nb2);
  for (const m of ed)
    for (const row of m)
      for (const v of row) {
        if (v < BRIDGE_XMAX) hist[Math.floor(v / bin)]++;
      }
  // Lowest median ED among the other (unbridged) pairs.
  let low = { name: '', med: Infinity };
  for (let p = 0; p < 30; p++)
    for (let q = p + 1; q < 30; q++) {
      if (p === Math.min(a, b) && q === Math.max(a, b)) continue;
      const v = ed.map((m) => m[p][q]).sort((u, w) => u - w);
      const med = (v[(v.length - 1) >> 1] + v[v.length >> 1]) / 2;
      if (med < low.med) low = { name: `${s.names[p]}–${s.names[q]}`, med };
    }
  // The KDE (a function) is evaluated here, at the histogram's bin centres below the cutoff.
  const bx = Array.from(hist, (_, i) => (i + 0.5) * bin);
  const kdeY = lm ? bx.map((xv) => (xv < BRIDGE_LM_CUTOFF ? lm.kde(xv) * lm.below.length * bin : NaN)) : null;
  return { ...info(s), a, b, lm: lm ? { threshold: lm.threshold } : null, kdeY, bridged, pairEd, hist, bin, low };
}

/* ---------- requests ---------- */

export type BcRequest =
  | { kind: 'det-metrics'; who: Who; ref: RefMode; corrThr: number }
  | { kind: 'det-pred'; who: Who; ref: RefMode; exclude: boolean[] }
  | { kind: 'det-traces'; who: Who; ref: RefMode; i0: number; i1: number }
  | { kind: 'prep'; extra: PrepExtra; amp: number; which: PrepWhich }
  | { kind: 'interp'; k: number; target: string; win: [number, number] }
  | { kind: 'bridge'; pair: string; mixPct: number };

export type DetMetrics = Awaited<ReturnType<typeof detMetrics>>;
export type DetTraces = Awaited<ReturnType<typeof detTraces>>;
export type PrepResult = Awaited<ReturnType<typeof prep>>;
export type InterpOut = Awaited<ReturnType<typeof interp>>;
export type BridgeOut = Awaited<ReturnType<typeof bridge>>;

export function bc(q: BcRequest): Promise<unknown> {
  switch (q.kind) {
    case 'det-metrics':
      return detMetrics(q.who, q.ref, q.corrThr);
    case 'det-pred':
      return detPred(q.who, q.ref, q.exclude);
    case 'det-traces':
      return detTraces(q.who, q.ref, q.i0, q.i1);
    case 'prep':
      return prep(q.extra, q.amp, q.which);
    case 'interp':
      return interp(q.k, q.target, q.win);
    case 'bridge':
      return bridge(q.pair, q.mixPct);
  }
}
