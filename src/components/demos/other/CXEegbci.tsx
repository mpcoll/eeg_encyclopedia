/**
 * Entropy and complexity of resting EEG with eyes open and closed (20 EEGBCI participants),
 * next to phase-randomised surrogates with the same power spectra.
 */
import { useEffect, useMemo, useState } from 'react';
import { useEegbciRest } from '../../../lib/data/useEegbciRest';
import { firFilter, mneFir } from '../../../lib/dsp/filterDesign';
import { welch } from '../../../lib/dsp/spectrum';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented, niceTicks } from '../ui';

const fmt = (v: number, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : '–');
import { cxEegbciCode } from './code/complexity';
import Legend from './Legend';
import { CX_SCALES, type CxJob, type CxRec } from './cxMeasures';

const SF = 160;
const START = 1600;
const N = 4096;
const SCALES = CX_SCALES;
const CHANNELS = ['F3', 'F4', 'Cz', 'Pz', 'O1', 'O2'];

interface Result {
  data: CxRec;
  surr: CxRec;
}

type Key = 'sampen' | 'pe' | 'lzc';
const MEAS: { key: Key; label: string }[] = [
  { key: 'sampen', label: 'Sample entropy' },
  { key: 'pe', label: 'Permutation entropy' },
  { key: 'lzc', label: 'Lempel-Ziv complexity' },
];

const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;

function PairedPanel(props: { title: string; open: number[]; closed: number[]; sOpen: number[]; sClosed: number[] }) {
  const W = 300;
  const H = 230;
  const m = { l: 40, r: 6, t: 22, b: 36 };
  const all = [...props.open, ...props.closed, ...props.sOpen, ...props.sClosed];
  let lo = Math.min(...all);
  let hi = Math.max(...all);
  const pad = (hi - lo) * 0.08 || 0.05;
  lo -= pad;
  hi += pad;
  const y = (v: number) => H - m.b - ((v - lo) / (hi - lo)) * (H - m.t - m.b);
  const gw = (W - m.l - m.r) / 2;
  const groups = [
    { name: 'Data', o: props.open, c: props.closed, color: 'var(--accent)' },
    { name: 'Surrogates', o: props.sOpen, c: props.sClosed, color: 'var(--c-pitfall)' },
  ];
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={props.title}>
      <text x={6} y={14} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>
        {props.title}
      </text>
      {niceTicks(lo, hi, 4).map((v) => (
        <g key={v}>
          <line className="grid" x1={m.l} x2={W - m.r} y1={y(v)} y2={y(v)} opacity={0.4} />
          <text className="tick" x={m.l - 4} y={y(v) + 4} textAnchor="end">
            {fmt(v, 2)}
          </text>
        </g>
      ))}
      {groups.map((g, gi) => {
        const xo = m.l + gw * gi + gw * 0.25;
        const xc = m.l + gw * gi + gw * 0.75;
        return (
          <g key={g.name}>
            {g.o.map((v, s) => (
              <line key={s} x1={xo} x2={xc} y1={y(v)} y2={y(g.c[s])} stroke="var(--text-muted)" strokeWidth={0.7} opacity={0.4} />
            ))}
            <line x1={xo} x2={xc} y1={y(mean(g.o))} y2={y(mean(g.c))} stroke={g.color} strokeWidth={3.5} />
            <text className="tick" x={xo} y={H - m.b + 13} textAnchor="middle">
              open
            </text>
            <text className="tick" x={xc} y={H - m.b + 13} textAnchor="middle">
              closed
            </text>
            <text x={(xo + xc) / 2} y={H - 5} textAnchor="middle" style={{ fontSize: 11, fontWeight: 700, fill: g.color, fontFamily: 'var(--font-sans)' }}>
              {g.name}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export default function CXEegbci() {
  const [chosen, setCh] = useState('O1');
  const [res, setRes] = useState<Record<string, Record<'open' | 'closed', Result[]>>>({});

  // Only the chosen electrode's file is fetched; while another loads, the last one stays (dimmed).
  const rest = useEegbciRest([chosen]);
  const d = rest.data;
  const err = rest.error ?? '';
  const ch = rest.channels?.[0] ?? chosen;

  const h = useMemo(() => mneFir({ sfreq: SF, lFreq: 1, hFreq: 40 }).h, []);

  const segs = useMemo(() => {
    if (!d) return null;
    const out = { open: [] as Float64Array[], closed: [] as Float64Array[] };
    (['open', 'closed'] as const).forEach((cond) => {
      d.data[cond].forEach((rec) => out[cond].push(firFilter(h, rec[ch], 'zero', true).slice(START, START + N)));
    });
    return out;
  }, [d, ch, h]);

  useEffect(() => {
    if (!segs || res[ch]?.closed.length === segs.closed.length) return;
    const acc: Record<'open' | 'closed', Result[]> = { open: [], closed: [] };
    const jobs: CxJob[] = [];
    segs.open.forEach((_, i) => {
      jobs.push({ cond: 'open', i, x: segs.open[i], seed: 1000 + 2 * i });
      jobs.push({ cond: 'closed', i, x: segs.closed[i], seed: 1000 + 2 * i + 1 });
    });
    // Seconds of computation per recording on a phone: done in a Web Worker, one recording at a time.
    const worker = new Worker(new URL('./cxEegbci.worker.ts', import.meta.url), { type: 'module' });
    let j = 0;
    worker.onmessage = (e: MessageEvent<{ cond: 'open' | 'closed'; i: number; result: Result }>) => {
      acc[e.data.cond][e.data.i] = e.data.result;
      j++;
      if (j % 4 === 0 || j === jobs.length) setRes((r) => ({ ...r, [ch]: { open: [...acc.open], closed: [...acc.closed] } }));
      if (j === jobs.length) worker.terminate();
    };
    worker.postMessage({ jobs });
    return () => worker.terminate();
  }, [segs, ch]); // eslint-disable-line react-hooks/exhaustive-deps

  const spec = useMemo(() => {
    if (!segs) return null;
    const avg = (cond: 'open' | 'closed') => {
      let freqs: number[] = [];
      let acc: number[] = [];
      segs[cond].forEach((x) => {
        const p = welch(x, SF, { nFft: 320, nOverlap: 160, window: 'hann', fmin: 1, fmax: 45 });
        freqs = Array.from(p.freqs);
        const db = Array.from(p.psd, (v) => 10 * Math.log10(v));
        acc = acc.length ? acc.map((a, k) => a + db[k]) : db;
      });
      return { freqs, db: acc.map((a) => a / segs[cond].length) };
    };
    return { open: avg('open'), closed: avg('closed') };
  }, [segs]);

  if (err) return <p className="demo-note">Could not load the demo data: {err}</p>;
  if (!d || !segs || !spec) return <p className="demo-note">Loading 20 participants’ resting EEG…</p>;

  const r = res[ch];
  const nDone = r ? r.open.filter(Boolean).length + r.closed.filter(Boolean).length : 0;
  const complete = r && nDone === 2 * segs.open.length;
  const pick = (cond: 'open' | 'closed', which: 'data' | 'surr', key: Key) => (r ? r[cond].map((q) => q[which][key]) : []);
  const mseMean = (cond: 'open' | 'closed', which: 'data' | 'surr') => SCALES.map((_, k) => mean(r[cond].map((q) => q[which].mse[k])));
  const nDown = (which: 'data' | 'surr', key: Key) => {
    const o = pick('open', which, key);
    const c = pick('closed', which, key);
    return o.filter((v, i) => c[i] < v).length;
  };

  return (
    <div>
      <div className="demo-controls">
        <Segmented label="Channel" options={CHANNELS.map((c) => ({ value: c, label: c }))} value={chosen} onChange={setCh} />
      </div>
      <div style={{ opacity: rest.busy ? 0.6 : 1, transition: 'opacity 0.15s' }} aria-busy={rest.busy}>
        <div className="demo-row">
          <LinePlot
            title={`Mean spectrum at ${ch}, 20 participants`}
            x={spec.open.freqs}
            series={[
              { y: spec.open.db, color: 'var(--accent)', label: 'eyes open' },
              { y: spec.closed.db, color: 'var(--c-pitfall)', label: 'eyes closed' },
            ]}
            xLabel="Frequency (Hz)"
            yLabel="Power (dB re 1 µV²/Hz)"
            height={230}
            width={420}
          />
          {complete ? (
            <LinePlot
              title="Multiscale entropy (mean of 20)"
              x={SCALES}
              series={[
                { y: mseMean('open', 'data'), color: 'var(--accent)', label: 'open' },
                { y: mseMean('closed', 'data'), color: 'var(--c-pitfall)', label: 'closed' },
                { y: mseMean('open', 'surr'), color: 'var(--accent)', dashed: true, label: 'open, surrogates' },
                { y: mseMean('closed', 'surr'), color: 'var(--c-pitfall)', dashed: true, label: 'closed, surrogates' },
              ]}
              xLabel="Scale (samples averaged)"
              yLabel="Sample entropy"
              height={230}
              width={420}
            />
          ) : (
            <p className="demo-note">
              Computing… {nDone} of {2 * segs.open.length} recordings (each: three measures and multiscale entropy, for the data and a surrogate)
            </p>
          )}
        </div>
        <Legend
          items={[
            { label: 'eyes open', color: 'var(--accent)' },
            { label: 'eyes closed', color: 'var(--c-pitfall)' },
            { label: 'surrogates (MSE)', color: 'var(--text-muted)', dashed: true },
          ]}
        />
        {complete && (
          <>
            <div className="demo-row">
              {MEAS.map((mm) => (
                <PairedPanel
                  key={mm.key}
                  title={mm.label}
                  open={pick('open', 'data', mm.key)}
                  closed={pick('closed', 'data', mm.key)}
                  sOpen={pick('open', 'surr', mm.key)}
                  sClosed={pick('closed', 'surr', mm.key)}
                />
              ))}
            </div>
            <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
              <table className="demo-table">
                <thead>
                  <tr>
                    <th style={{ textAlign: 'left' }}>Closed − open (mean of 20)</th>
                    {MEAS.map((mm) => (
                      <th key={mm.key}>{mm.label}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {(['data', 'surr'] as const).map((w) => (
                    <tr key={w}>
                      <td>{w === 'data' ? 'Data' : 'Phase-randomized surrogates'}</td>
                      {MEAS.map((mm) => (
                        <td key={mm.key} style={{ textAlign: 'right', fontFamily: 'var(--font-mono)' }}>
                          {fmt(mean(pick('closed', w, mm.key)) - mean(pick('open', w, mm.key)), 3)} ({nDown(w, mm.key)}/20 lower)
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
      <CodeBlock code={cxEegbciCode({ channel: ch })} title="Python (MNE + antropy): the same recordings and measures" note="The browser starts from the stored copy of each recording (average reference, 0.5 Hz high-pass, 16-bit), then applies MNE’s default 1–40 Hz FIR filter; values agree with antropy to rounding." />
    </div>
  );
}
