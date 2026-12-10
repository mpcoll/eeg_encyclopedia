/**
 * Measuring ERP CORE components (Kappenman et al., 2021) per participant: mean amplitude, peak
 * amplitude or 50% area latency in a window, for each condition and for the difference wave; and
 * how the condition effect depends on where the window is placed.
 */
import { useEffect, useMemo, useState } from 'react';
import { fractionalAreaLatency, peak, type Polarity } from '../../../lib/dsp/erpMeasures';
import { loadErpcoreAverages, meanInWindow, type ErpcoreAverages, type ErpcoreParadigm } from '../../../lib/data/erpcore';
import { pTwoSided } from '../../../lib/dsp/stats';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import EMStrip from './emStrip';
import { realDataCode } from './code/erpMeasurement';
import type { ErpcorePythonParadigm } from './code/erpcore';

type Para = Extract<ErpcoreParadigm, 'p3' | 'n170' | 'n400' | 'mmn' | 'ern'>;
type Measure = 'mean' | 'peak' | 'fal';
const PARAS: { value: Para; label: string }[] = [
  { value: 'p3', label: 'P3' },
  { value: 'n170', label: 'N170' },
  { value: 'n400', label: 'N400' },
  { value: 'mmn', label: 'MMN' },
  { value: 'ern', label: 'ERN' },
];
const C1 = 'var(--c-pitfall)';
const C2 = 'var(--accent)';
const CD = 'var(--c-decide)';

const nearest = (times: Float64Array, ms: number) => {
  let best = 0;
  for (let i = 1; i < times.length; i++) if (Math.abs(times[i] * 1000 - ms) < Math.abs(times[best] * 1000 - ms)) best = i;
  return best;
};

/** Score one waveform. The window is snapped to the nearest samples (ERPLAB's convention, as in ERP CORE). */
function score(x: Float64Array, times: Float64Array, win: [number, number], m: Measure, pol: Polarity): number {
  if (m === 'mean') return meanInWindow(x, times, win);
  const t0 = times[nearest(times, win[0])];
  const t1 = times[nearest(times, win[1])];
  return m === 'peak' ? peak(x, times, t0, t1, pol).amplitude : fractionalAreaLatency(x, times, t0, t1, 0.5, pol) * 1000;
}

function oneSample(v: number[]) {
  const x = v.filter(Number.isFinite);
  const n = x.length;
  const mean = x.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(x.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1));
  const t = mean / (sd / Math.sqrt(n));
  return { n, mean, sd, t, p: pTwoSided(t, n - 1), dz: mean / sd };
}

export default function EMRealData() {
  const [para, setPara] = useState<Para>('p3');
  const [data, setData] = useState<ErpcoreAverages | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [measure, setMeasure] = useState<Measure>('mean');
  const [win, setWin] = useState<[number, number] | null>(null);

  useEffect(() => {
    let live = true;
    setData(null);
    loadErpcoreAverages(para)
      .then((d) => {
        if (!live) return;
        setData(d);
        setWin(d.meta.measurement.window_ms);
      })
      .catch((e) => live && setError(String(e)));
    return () => {
      live = false;
    };
  }, [para]);

  const res = useMemo(() => {
    if (!data || !win) return null;
    const { meta, times } = data;
    const ch = meta.channels.indexOf(meta.measurement.channel);
    const pol: Polarity = meta.measurement.area_latency_polarity === 'positive' ? 'pos' : 'neg';
    const nS = meta.subjects.length;
    const x1 = data.data[0].map((s) => s[ch]);
    const x2 = data.data[1].map((s) => s[ch]);
    const d = x1.map((x, s) => x.map((v, i) => v - x2[s][i]));
    const s1 = x1.map((x) => score(x, times, win, measure, pol));
    const s2 = x2.map((x) => score(x, times, win, measure, pol));
    const sd = d.map((x) => score(x, times, win, measure, pol));
    const stats = oneSample(sd);
    const ga = (xs: Float64Array[]) => Array.from(times, (_, i) => xs.reduce((a, x) => a + x[i], 0) / nS);
    // Window sweep: t of the difference-wave mean amplitude for every window position of the same width.
    const width = win[1] - win[0];
    const centres: number[] = [];
    const tvals: number[] = [];
    const t0ms = times[0] * 1000;
    const t1ms = times[times.length - 1] * 1000;
    for (let c = t0ms + width / 2; c <= t1ms - width / 2; c += 4) {
      centres.push(c);
      tvals.push(oneSample(d.map((x) => meanInWindow(x, times, [c - width / 2, c + width / 2]))).t);
    }
    const official = meta.measurement.window_ms;
    const isOfficial = win[0] === official[0] && win[1] === official[1];
    const authorDev =
      measure === 'mean' && isOfficial ? Math.max(...sd.map((v, s) => Math.abs(v - meta.authors_scores.mean_amp_diff[s]))) : null;
    let best = 0;
    tvals.forEach((t, i) => {
      if (Math.abs(t) > Math.abs(tvals[best])) best = i;
    });
    return {
      meta,
      ms: Array.from(times, (t) => t * 1000),
      g1: ga(x1),
      g2: ga(x2),
      gd: ga(d),
      s1,
      s2,
      sd,
      stats,
      centres,
      tvals,
      best: { c: centres[best], t: tvals[best] },
      authorDev,
      isOfficial,
    };
  }, [data, win, measure]);

  const controls = (
    <div className="demo-controls">
      <Segmented label="Component" value={para} onChange={setPara} options={PARAS} />
      <Segmented
        label="Measure"
        value={measure}
        onChange={setMeasure}
        options={[
          { value: 'mean', label: 'Mean amplitude' },
          { value: 'peak', label: 'Peak amplitude' },
          { value: 'fal', label: '50% area latency' },
        ]}
      />
    </div>
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!res || !win || !data)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading ERP CORE averages…</p>
      </div>
    );

  const { meta } = res;
  const [c1, c2] = meta.conditions;
  const unit = measure === 'fal' ? 'ms' : 'µV';
  const official = meta.measurement.window_ms;
  const lo = Math.round(res.ms[0] / 10) * 10;
  const hi = Math.round(res.ms[res.ms.length - 1] / 10) * 10;
  const pStr = (p: number) => (p < 0.001 ? '< .001' : `= ${p.toFixed(3).replace(/^0/, '')}`);
  const groups =
    measure === 'fal'
      ? [{ label: `${c1} − ${c2}`, values: res.sd, color: CD }]
      : [
          { label: c1, values: res.s1, color: C1 },
          { label: c2, values: res.s2, color: C2 },
          { label: 'difference wave', values: res.sd, color: CD },
        ];
  const nUndef = res.sd.filter((v) => !Number.isFinite(v)).length;

  return (
    <div>
      {controls}
      <div className="demo-controls">
        <Slider label="Window start" value={win[0]} min={lo} max={win[1] - 20} step={10} unit="ms" onChange={(v) => setWin([v, win[1]])} />
        <Slider label="Window end" value={win[1]} min={win[0] + 20} max={hi} step={10} unit="ms" onChange={(v) => setWin([win[0], v])} />
        <div style={{ alignSelf: 'end' }}>
          <button type="button" className="demo-button" onClick={() => setWin(official)} disabled={res.isOfficial}>
            ERP CORE window ({official[0]}–{official[1]} ms)
          </button>
        </div>
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">
            Grand averages at {meta.measurement.channel}, {meta.subjects.length} participants
          </div>
          <LinePlot
            x={res.ms}
            width={400}
            height={240}
            xLabel={`Time (ms, ${meta.lock}-locked)`}
            yLabel="µV"
            spans={[{ x0: win[0], x1: win[1] }]}
            series={[
              { y: res.g1, color: C1 },
              { y: res.g2, color: C2 },
              { y: res.gd, color: CD, dashed: true },
            ]}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: C1 }}>{c1}</span>
            <span style={{ ['--sw' as string]: C2 }}>{c2}</span>
            <span style={{ ['--sw' as string]: CD }}>difference ({c1} − {c2})</span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">One score per participant</div>
          <EMStrip groups={groups} yLabel={measure === 'fal' ? '50% area latency (ms)' : `${measure === 'mean' ? 'mean' : 'peak'} amplitude (µV)`} refLine={measure === 'fal' ? undefined : { y: 0 }} />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          difference wave: <b>{fmt(res.stats.mean, 3)}</b> ± {fmt(res.stats.sd, 2)} {unit}
          {measure !== 'fal' && (
            <>
              , t({res.stats.n - 1}) = <b>{fmt(res.stats.t, 3)}</b>, p <b>{pStr(res.stats.p)}</b>, d<sub>z</sub> = <b>{fmt(res.stats.dz, 2)}</b>
            </>
          )}
        </span>
        {nUndef > 0 && <span>undefined for {nUndef} participant{nUndef > 1 ? 's' : ''} (no area of the expected polarity in the window)</span>}
        {res.authorDev !== null && (
          <span>
            matches the authors’ published scores for all {meta.subjects.length} participants (largest deviation <b>{res.authorDev.toFixed(4)}</b> µV)
          </span>
        )}
      </div>
      <div className="demo-sub" style={{ marginTop: '1rem' }}>
        The same test with a {win[1] - win[0]} ms mean-amplitude window placed anywhere in the epoch
      </div>
      <LinePlot
        x={res.centres}
        xDomain={[res.ms[0], res.ms[res.ms.length - 1]]}
        height={180}
        xLabel="Window centre (ms)"
        yLabel="t"
        spans={[{ x0: win[0], x1: win[1] }]}
        vlines={[{ x: (official[0] + official[1]) / 2, label: 'ERP CORE', color: 'var(--text-muted)' }]}
        series={[{ y: res.tvals, color: CD }]}
        dots={[{ x: res.best.c, y: res.best.t, color: 'var(--c-pitfall)' }]}
      />
      <p className="demo-note">
        Each point is the t-value of the difference-wave mean amplitude in a window of the current width centred there. The largest |t| (red dot, t ={' '}
        {fmt(res.best.t, 3)} at {Math.round(res.best.c)} ms) is where a window chosen from the difference would land.
        {measure === 'peak' ? ' The authors measure peaks after a 20 Hz low-pass filter; these peaks are on the unfiltered averages, so they differ from the published values.' : ''}
      </p>
      <CodeBlock
        code={realDataCode({
          paradigm: meta.paradigm as ErpcorePythonParadigm,
          channel: meta.measurement.channel,
          win,
          measure,
          pol: meta.measurement.area_latency_polarity,
          conditions: meta.conditions,
        })}
        note="The code downloads the authors’ epoch files (about 8 MB per participant) for the first three participants and averages the epochs they did not flag; add participants to SUBJECTS to reproduce the full group."
      />
    </div>
  );
}
