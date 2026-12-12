/**
 * ASRealData's computation (frontal alpha asymmetry of the 20 resting-state participants under the
 * chosen analysis settings), run in a Web Worker (asReal.worker.ts): a few hundred Welch spectra
 * take seconds on a phone. The worker loads the data and keeps it, and the IAFs, between requests.
 */
import { loadEegbciRest, type EegbciRestData } from '../../../lib/data/eegbciRest';
import { welch } from '../../../lib/dsp/spectrum';
import type { BandMode, Cond, Pair, Ref } from './code/asymmetry';

const FIXED: [number, number] = [8, 13]; // COBIDAS MEEG alpha band: 8 to < 13 Hz

/** Mean PSD over a band that includes its lower edge and excludes its upper one (COBIDAS MEEG: alpha = 8 to < 13 Hz). */
function bandMeanHalfOpen(freqs: ArrayLike<number>, psd: ArrayLike<number>, band: [number, number]): number {
  let s = 0;
  let c = 0;
  for (let i = 0; i < freqs.length; i++) if (freqs[i] >= band[0] && freqs[i] < band[1]) (s += psd[i]), c++;
  return c ? s / c : NaN;
}


function corr(a: number[], b: number[]): number {
  const n = a.length;
  const ma = a.reduce((s, v) => s + v, 0) / n;
  const mb = b.reduce((s, v) => s + v, 0) / n;
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (let i = 0; i < n; i++) {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) ** 2;
    sbb += (b[i] - mb) ** 2;
  }
  return sab / Math.sqrt(saa * sbb);
}

function psdOf(x: Float64Array, sfreq: number, seg: number) {
  const n = Math.round(seg * sfreq);
  return welch(x, sfreq, { nFft: n, nPerSeg: n, nOverlap: Math.floor(n / 2), window: 'hamming', fmin: 1, fmax: 30 });
}

/** Individual alpha frequency: peak of the eyes-closed posterior spectrum (O1, O2, Pz), 7–14 Hz, 4 s segments. */
export function iaf(rec: Record<string, Float64Array>, sfreq: number): number {
  const ps = ['O1', 'O2', 'Pz'].map((ch) => psdOf(rec[ch], sfreq, 4));
  const f = ps[0].freqs;
  let best = 10;
  let bestP = -Infinity;
  for (let i = 0; i < f.length; i++) {
    if (f[i] < 7 || f[i] > 14) continue;
    const p = (ps[0].psd[i] + ps[1].psd[i] + ps[2].psd[i]) / 3;
    if (p > bestP) (bestP = p), (best = f[i]);
  }
  return best;
}

/** Scores of every participant under the given settings, and the summary statistics shown in the demo. */
export function asymmetryScores(
  data: EegbciRestData,
  iafs: number[],
  o: { pair: Pair; ref: Ref; band: BandMode; seg: number; cond: Cond },
) {
  const { pair, ref, band, seg, cond } = o;
  const sf = data.meta.sfreq;
  const [R, L] = pair === 'F4F3' ? ['F4', 'F3'] : ['F8', 'F7'];
  const half = Math.floor(data.meta.n_times / 2);
  const score = (rec: Record<string, Float64Array>, s: number, r: Ref, i0 = 0, i1 = data.meta.n_times) => {
    const sig = (ch: string) => {
      const x = rec[ch].subarray(i0, i1);
      if (r === 'average') return x;
      const cz = rec.Cz.subarray(i0, i1);
      return Float64Array.from(x, (v, i) => v - cz[i]);
    };
    const b: [number, number] = band === 'fixed' ? FIXED : [iafs[s] - 2, iafs[s] + 2];
    const pr = psdOf(sig(R), sf, seg);
    const pl = psdOf(sig(L), sf, seg);
    return Math.log(bandMeanHalfOpen(pr.freqs, pr.psd, b)) - Math.log(bandMeanHalfOpen(pl.freqs, pl.psd, b));
  };
  const subj = data.meta.subjects.map((_, s) => s);
  const open = subj.map((s) => score(data.data.open[s], s, ref));
  const closed = subj.map((s) => score(data.data.closed[s], s, ref));
  const sel = cond === 'open' ? data.data.open : data.data.closed;
  const first = subj.map((s) => score(sel[s], s, ref, 0, half));
  const second = subj.map((s) => score(sel[s], s, ref, half));
  const cur = cond === 'open' ? open : closed;
  const other = subj.map((s) => score(sel[s], s, ref === 'average' ? 'Cz' : 'average'));
  const [avg, cz] = ref === 'average' ? [cur, other] : [other, cur];
  const flips = avg.filter((v, i) => Math.sign(v) !== Math.sign(cz[i])).length;
  const all = [...open, ...closed, ...first, ...second, ...avg, ...cz];
  const lim = Math.ceil(Math.max(...all.map(Math.abs)) * 10 + 0.5) / 10;
  const mean = cur.reduce((a, v) => a + v, 0) / cur.length;
  const sd = Math.sqrt(cur.reduce((a, v) => a + (v - mean) ** 2, 0) / (cur.length - 1));
  const rHalf = corr(first, second);
  return { open, closed, first, second, avg, cz, flips, lim, mean, sd, rStates: corr(open, closed), rHalf, sb: (2 * rHalf) / (1 + rHalf), rRef: corr(avg, cz), n: subj.length };
}

export interface AsRealRequest {
  pair: Pair;
  ref: Ref;
  band: BandMode;
  seg: number;
  cond: Cond;
}

let loaded: Promise<{ data: EegbciRestData; iafs: number[] }> | null = null;

export async function asReal(q: AsRealRequest) {
  loaded ??= loadEegbciRest().then((data) => ({ data, iafs: data.data.closed.map((rec) => iaf(rec, data.meta.sfreq)) }));
  const { data, iafs } = await loaded;
  return { ...asymmetryScores(data, iafs, q), q };
}
export type AsRealResult = Awaited<ReturnType<typeof asReal>>;
