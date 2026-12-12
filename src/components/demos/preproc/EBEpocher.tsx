/**
 * Real data: from a continuous recording to epochs (preprocessing/epoching-baseline).
 * ERP CORE participant 13, 150 s of the raw P3 (oddball) recording at 256 Hz, re-referenced to
 * the mean of P9 and P10. Event markers -> epochs (tmin, tmax) -> baseline -> averages.
 */
import { useEffect, useMemo, useState } from 'react';
import { Checkbox, LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadErpcoreRaw, rereference, type ErpcoreRaw } from '../../../lib/data/erpcoreRaw';
import { mneFilter } from '../../../lib/dsp/pipelineFilter';
import { averageOf, baselineCorrect, cutEpochs, windowMean } from '../../../lib/dsp/epochBaseline';
import { epocherCode } from './code/epochingBaseline';

const num = (v: number, d = 2) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
const CHANNELS = ['Pz', 'Cz', 'Fz', 'FP1'] as const;
type Ch = (typeof CHANNELS)[number];
const VIEW_S = 12;
export const LCD_DELAY_S = 0.026;
const P3_WIN: [number, number] = [0.3, 0.6];

/** Epochs of one channel around the stimulus events, their averages and the P3 readouts. */
export function epochRaw(raw: ErpcoreRaw, signal: ArrayLike<number>, o: { tmin: number; tmax: number; shift: boolean; useBase: boolean }) {
  const { tmin, tmax, shift, useBase } = o;
  const fs = raw.meta.sfreq;
  const d = shift ? Math.round(LCD_DELAY_S * fs) : 0;
  const stim = raw.meta.events.filter((e) => e.type === 'rare' || e.type === 'frequent');
  const out = { rare: [] as Float64Array[], frequent: [] as Float64Array[], times: new Float64Array(0) as Float64Array<ArrayBufferLike>, dropped: 0, overlap: 0 };
  const cut = cutEpochs(signal, fs, stim.map((e) => e.sample + d), tmin, tmax);
  out.times = cut.times;
  out.dropped = stim.length - cut.kept.length;
  const b: [number | null, number] = [tmin <= -0.2 ? -0.2 : null, 0];
  cut.kept.forEach((k, j) => {
    const e = useBase ? baselineCorrect(cut.epochs[j], cut.times, b[0], b[1]) : cut.epochs[j];
    out[stim[k].type as 'rare' | 'frequent'].push(e);
    const s = stim[k].sample;
    if (stim.some((q, m) => m !== k && q.sample > s + tmin * fs && q.sample < s + tmax * fs)) out.overlap++;
  });
  const ra = averageOf(out.rare);
  const fa = averageOf(out.frequent);
  const diff = ra.map((v, i) => v - fa[i]);
  const p3 = windowMean(diff, cut.times, P3_WIN[0], P3_WIN[1]);
  let iPk = -1;
  cut.times.forEach((t, i) => {
    if (t >= 0.25 && t <= 0.7 && (iPk < 0 || diff[i] > diff[iPk])) iPk = i;
  });
  return { ...out, ra, fa, diff, p3, peak: iPk >= 0 ? cut.times[iPk] : NaN, b, nStim: stim.length };
}

export default function EBEpocher() {
  const [raw, setRaw] = useState<ErpcoreRaw | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadErpcoreRaw('typical').then(setRaw, (e) => setError(String(e)));
  }, []);
  const [ch, setCh] = useState<Ch>('Pz');
  const [filt, setFilt] = useState(true);
  const [shift, setShift] = useState(true);
  const [useBase, setUseBase] = useState(true);
  const [tmin, setTmin] = useState(-0.2);
  const [tmax, setTmax] = useState(0.8);
  const [view0, setView0] = useState(16);

  const ref = useMemo(() => (raw ? rereference(raw.data, raw.meta.channels, 'p9p10') : null), [raw]);
  const signal = useMemo(() => {
    if (!raw || !ref) return null;
    const x = ref[raw.meta.channels.indexOf(ch)];
    return filt ? mneFilter(x, raw.meta.sfreq, 0.1, 30) : x;
  }, [raw, ref, ch, filt]);

  const ep = useMemo(() => (raw && signal ? epochRaw(raw, signal, { tmin, tmax, shift, useBase }) : null), [raw, signal, tmin, tmax, shift, useBase]);

  const controls = (
    <div className="demo-controls">
      <Segmented label="Channel" options={CHANNELS.map((c) => ({ value: c, label: c }))} value={ch} onChange={setCh} />
      <Slider label="Epoch start (tmin)" value={tmin} min={-1} max={0} step={0.05} unit="s" onChange={setTmin} />
      <Slider label="Epoch end (tmax)" value={tmax} min={0.3} max={2} step={0.05} unit="s" onChange={setTmax} />
      <Slider label="Continuous view from" value={view0} min={0} max={150 - VIEW_S} step={1} unit="s" onChange={setView0} />
      <Checkbox label="0.1–30 Hz band-pass on the continuous data" checked={filt} onChange={setFilt} />
      <Checkbox label="Shift stimulus events 26 ms later (monitor delay)" checked={shift} onChange={setShift} />
      <Checkbox label="Baseline −200 to 0 ms" checked={useBase} onChange={setUseBase} />
    </div>
  );
  const code = (
    <CodeBlock
      code={epocherCode({ ch, filt, shift, useBase, tmin, tmax })}
      title="MNE-Python: the same epochs from the raw recording"
      note="Downloads participant 13's raw recording (about 67 MB) from OSF and rebuilds the demo's excerpt. The printed counts and amplitudes match the readouts."
    />
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!raw || !signal || !ep)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading 150 s of raw ERP CORE data…</p>
        {code}
      </div>
    );

  const fs = raw.meta.sfreq;
  const i0 = Math.round(view0 * fs);
  const i1 = Math.min(signal.length, i0 + VIEW_S * fs);
  const step = 2; // plot every 2nd sample of the continuous view
  const tv: number[] = [];
  const yv: number[] = [];
  for (let i = i0; i < i1; i += step) {
    tv.push(raw.times[i]);
    yv.push(signal[i]);
  }
  const d = shift ? Math.round(LCD_DELAY_S * fs) / fs : 0;
  const inView = raw.meta.events.filter((e) => e.time_s >= view0 && e.time_s <= view0 + VIEW_S);
  const stimView = inView.filter((e) => e.type === 'rare' || e.type === 'frequent');
  const yAbs = Math.max(20, ...yv.map(Math.abs));
  const yLim = Math.ceil((yAbs * 1.1) / 10) * 10;
  const tMs = Array.from(ep.times, (t) => t * 1000);
  const all = [...ep.ra, ...ep.fa];
  const elo = Math.floor(Math.min(-5, ...all) - 1);
  const ehi = Math.ceil(Math.max(5, ...all) + 1);
  return (
    <div>
      {controls}
      <div className="demo-panel-title">Continuous recording, {ch} (P9/P10 reference), with the epochs that will be cut</div>
      <LinePlot
        x={tv}
        height={200}
        yDomain={[-yLim, yLim]}
        xLabel="Time in the excerpt (s)"
        yLabel="µV"
        spans={stimView.map((e) => ({ x0: e.time_s + d + tmin, x1: e.time_s + d + tmax, color: e.type === 'rare' ? 'var(--c-pitfall)' : 'var(--accent)' }))}
        vlines={inView.map((e) => ({
          x: e.type.startsWith('response') ? e.time_s : e.time_s + d,
          color: e.type === 'rare' ? 'var(--c-pitfall)' : e.type === 'frequent' ? 'var(--accent)' : 'var(--text-muted)',
        }))}
        series={[{ y: yv, color: 'var(--text)' }]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>rare stimulus and its epoch</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>frequent stimulus and its epoch</span>
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>response</span>
      </div>
      <div className="demo-panel-title" style={{ marginTop: '0.6rem' }}>
        Averages of the epochs at {ch}
      </div>
      <LinePlot
        x={tMs}
        height={240}
        yDomain={[elo, ehi]}
        xLabel="Time from the stimulus (ms)"
        yLabel="µV"
        vlines={[{ x: 0 }]}
        // A span cut short by the epoch's ends keeps its label only while there is room for it.
        spans={[
          ...(useBase ? [{ x0: (ep.b[0] ?? ep.times[0]) * 1000, x1: 0, label: 'baseline', color: 'var(--text-muted)' }] : []),
          { x0: P3_WIN[0] * 1000, x1: Math.min(P3_WIN[1], tmax) * 1000, label: '300–600', color: 'var(--c-decide)' },
        ].map((sp) => ({ ...sp, label: sp.x1 - sp.x0 >= 120 ? sp.label : undefined }))}
        series={[
          { y: Array.from(ep.ra), color: 'var(--c-pitfall)' },
          { y: Array.from(ep.fa), color: 'var(--accent)' },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>rare ({ep.rare.length} epochs)</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>frequent ({ep.frequent.length} epochs)</span>
      </div>
      <div className="demo-readout">
        <span>
          epochs: <b>{ep.rare.length}</b> rare, <b>{ep.frequent.length}</b> frequent ({ep.dropped} of {ep.nStim} stimuli dropped: epoch outside the recording)
        </span>
        <span>
          epochs that contain another stimulus: <b>{ep.overlap}</b>
        </span>
        <span>
          rare − frequent, 300–600 ms: <b>{num(ep.p3)} µV</b>; largest difference at <b>{Math.round(ep.peak * 1000)} ms</b>
        </span>
      </div>
      <p className="demo-note">
        Real data: ERP CORE participant 13, raw P3 recording (BioSemi, no hardware high-pass), 150 s cropped and resampled to 256 Hz, nothing else done. With
        only 150 s there are few rare trials, so the averages are noisy (the authors’ average for this participant used 29 rare and 138 frequent epochs from the whole recording, correct responses only). Each shaded span in the top
        panel is one epoch; responses (grey lines) are not used here.
      </p>
      {code}
    </div>
  );
}
