/**
 * Frontal alpha asymmetry, ln(right) − ln(left) alpha power, for the 20 participants of the
 * resting-state data, and how much it depends on analysis choices: eyes open vs eyes closed,
 * first vs second half of the recording, average vs Cz reference.
 */
import { useEffect, useMemo, useState } from 'react';
import { loadEegbciRest, type EegbciRestData } from '../../../lib/data/eegbciRest';
import { welch } from '../../../lib/dsp/spectrum';
import { LinePlot, Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { asymmetryRealCode, type BandMode, type Cond, type Pair, type Ref } from './code/asymmetry';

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

export default function ASRealData() {
  const [data, setData] = useState<EegbciRestData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pair, setPair] = useState<Pair>('F4F3');
  const [ref, setRef] = useState<Ref>('average');
  const [band, setBand] = useState<BandMode>('fixed');
  const [seg, setSeg] = useState(2);
  const [cond, setCond] = useState<Cond>('closed');
  useEffect(() => {
    loadEegbciRest().then(setData, (e: Error) => setError(e.message));
  }, []);

  const iafs = useMemo(() => (data ? data.data.closed.map((rec) => iaf(rec, data.meta.sfreq)) : null), [data]);
  const res = useMemo(() => (data && iafs ? asymmetryScores(data, iafs, { pair, ref, band, seg, cond }) : null), [data, iafs, pair, ref, band, seg, cond]);

  const controls = (
    <div className="demo-controls">
      <Segmented<Pair> label="Electrode pair" value={pair} onChange={setPair} options={[{ value: 'F4F3', label: 'F4 − F3' }, { value: 'F8F7', label: 'F8 − F7' }]} />
      <Segmented<Ref> label="Reference" value={ref} onChange={setRef} options={[{ value: 'average', label: 'Average' }, { value: 'Cz', label: 'Cz' }]} />
      <Segmented<BandMode> label="Alpha band" value={band} onChange={setBand} options={[{ value: 'fixed', label: '8 to <13 Hz' }, { value: 'iaf', label: 'IAF ± 2 Hz' }]} />
      <Segmented<string> label="Welch segments" value={String(seg)} onChange={(v) => setSeg(Number(v))} options={[{ value: '1', label: '1 s' }, { value: '2', label: '2 s' }, { value: '4', label: '4 s' }]} />
      <Segmented<Cond> label="Recording (halves, references)" value={cond} onChange={setCond} options={[{ value: 'closed', label: 'Eyes closed' }, { value: 'open', label: 'Eyes open' }]} />
    </div>
  );
  const code = <CodeBlock code={asymmetryRealCode({ pair, ref, band, seg, cond })} />;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!res) return <div>{controls}<p className="demo-readout">Loading the data…</p></div>;

  const L = res.lim;
  const ident = { y: [-L, L], color: 'var(--text-muted)', dashed: true };
  const scatter = (title: string, xs: number[], ys: number[], xl: string, yl: string, color: string) => (
    <div>
      <div className="demo-panel-title">{title}</div>
      <LinePlot
        x={[-L, L]}
        width={300}
        height={290}
        xDomain={[-L, L]}
        yDomain={[-L, L]}
        xLabel={xl}
        yLabel={yl}
        series={[ident]}
        dots={xs.map((x, i) => ({ x, y: ys[i], color }))}
      />
    </div>
  );
  const [R, Lc] = pair === 'F4F3' ? ['F4', 'F3'] : ['F8', 'F7'];
  const condLabel = cond === 'closed' ? 'eyes closed' : 'eyes open';
  return (
    <div>
      {controls}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(185px, 1fr))', gap: '0.5rem 1rem' }}>
        {scatter('Open vs closed', res.open, res.closed, 'eyes open', 'eyes closed', 'var(--accent)')}
        {scatter('First vs second half', res.first, res.second, 'first 30 s', 'last 30 s', 'var(--c-pitfall)')}
        {scatter('Average vs Cz', res.avg, res.cz, 'average reference', 'Cz reference', 'var(--c-choose)')}
      </div>
      <div className="demo-readout">
        <span>score ln({R}) − ln({Lc}), {condLabel}: mean <b>{res.mean.toFixed(2)}</b>, SD across participants <b>{res.sd.toFixed(2)}</b></span>
        <span>eyes open vs closed: r = <b>{res.rStates.toFixed(2)}</b></span>
        <span>split-half r = <b>{res.rHalf.toFixed(2)}</b> (Spearman–Brown reliability of 60 s: <b>{res.sb.toFixed(2)}</b>)</span>
        <span>average vs Cz: r = <b>{res.rRef.toFixed(2)}</b>; sign differs for <b>{res.flips}</b> of {res.n} participants</span>
      </div>
      {code}
    </div>
  );
}
