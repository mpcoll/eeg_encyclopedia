/**
 * Real data: the ERP CORE P3 at Pz. The response follows the stimulus by a few hundred ms, so
 * stimulus-locked averages contain response-locked activity and vice versa. Time-expanded
 * regression separates them (in the browser for four participants; precomputed with MNE for all).
 */
import { useEffect, useMemo, useState } from 'react';
import { Checkbox, LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { expandedPrediction } from '../../../lib/dsp/glm';
import { analyseSubject, baselined, loadOverlapData, type OverlapData } from './overlapData';
import { Legend, WrapSeg, peakIn } from './glmShared';
import { overlapRealCode } from './code/glm';

type Ev = 'rare' | 'frequent' | 'resp';

export default function OCRealP3() {
  const [data, setData] = useState<OverlapData | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadOverlapData().then(setData, (e) => setError(String(e)));
  }, []);
  const [who, setWho] = useState('all');
  const [ev, setEv] = useState<Ev>('rare');
  const [rejectPz, setRejectPz] = useState(100);
  const [useVeog, setUseVeog] = useState(false);
  const [rejectVeog, setRejectVeog] = useState(200);
  const [stripStart, setStripStart] = useState(60);

  const idx = data && who !== 'all' ? data.meta.shipped.findIndex((s) => String(s.subject) === who) : -1;
  const single = useMemo(() => (data && idx >= 0 ? analyseSubject(data, idx, { rejectPz, rejectVeog: useVeog ? rejectVeog : null }) : null), [data, idx, rejectPz, useVeog, rejectVeog]);

  const view = useMemo(() => {
    if (!data) return null;
    const sf = data.meta.sfreq;
    const W = data.meta.window_s;
    const stimT = Float64Array.from({ length: Math.round(W.stim[1] * sf) - Math.round(W.stim[0] * sf) + 1 }, (_, k) => (Math.round(W.stim[0] * sf) + k) / sf);
    const respT = Float64Array.from({ length: Math.round(W.resp[1] * sf) - Math.round(W.resp[0] * sf) + 1 }, (_, k) => (Math.round(W.resp[0] * sf) + k) / sf);
    const times = ev === 'resp' ? respT : stimT;
    let avg: Float64Array;
    let dec: Float64Array;
    let extra: { pct: number; vi: number | null; rt: number; n: number };
    if (single) {
      avg = single.avg[ev];
      dec = single.dec[ev];
      const q = ev === 'rare' ? 0 : ev === 'frequent' ? 1 : 2;
      const g = data.meta.group.find((x) => String(x.subject) === who)!;
      extra = { pct: single.pctRejected, vi: single.varianceInflation[q], rt: g.median_rt_ms, n: single.n[ev] };
    } else {
      const G = data.meta.group;
      avg = new Float64Array(times.length);
      dec = new Float64Array(times.length);
      for (const g of G)
        for (let k = 0; k < times.length; k++) {
          avg[k] += g.avg[ev][k] / G.length;
          dec[k] += g.dec[ev][k] / G.length;
        }
      const mean = (f: (g: (typeof G)[number]) => number) => G.reduce((s, g) => s + f(g), 0) / G.length;
      extra = { pct: mean((g) => g.pct_rejected), vi: null, rt: mean((g) => g.median_rt_ms), n: mean((g) => g.n[ev]) };
    }
    const decShown = ev === 'resp' ? dec : baselined(dec, times, [-0.2, 0]);
    const lo = ev === 'resp' ? -0.2 : 0.25;
    const hi = ev === 'resp' ? 0.3 : 0.7;
    return {
      tMs: Array.from(times, (t) => Math.round(t * 1000)),
      avg,
      dec: decShown,
      pa: peakIn(avg, times, lo, hi),
      pd: peakIn(decShown, times, lo, hi),
      extra,
    };
  }, [data, single, ev, who]);

  const strip = useMemo(() => {
    if (!data || !single || idx < 0) return null;
    const sf = data.meta.sfreq;
    const y = data.pz[idx];
    const pred = expandedPrediction(y.length, single.predictors, single.fit);
    const i0 = Math.min(Math.round(stripStart * sf), y.length - 8 * sf);
    const n = 8 * sf;
    const x = Array.from({ length: n }, (_, i) => (i0 + i) / sf);
    const evs = data.meta.shipped[idx].events.filter((e) => e[0] >= i0 && e[0] < i0 + n);
    const rej = single.reject;
    const spans: { x0: number; x1: number; color: string }[] = [];
    for (let i = i0; i < i0 + n; i++)
      if (rej[i] && (i === i0 || !rej[i - 1])) {
        let j = i;
        while (j < i0 + n && rej[j]) j++;
        spans.push({ x0: i / sf, x1: j / sf, color: 'var(--c-pitfall)' });
      }
    return {
      x,
      y: Array.from(y.slice(i0, i0 + n)),
      pred: Array.from(pred.slice(i0, i0 + n)),
      vlines: evs.map((e) => ({ x: e[0] / sf, color: e[1] === 3 ? 'var(--c-decide)' : e[1] === 1 ? 'var(--accent)' : 'var(--text-muted)' })),
      spans,
      maxStart: Math.floor(y.length / sf - 8),
    };
  }, [data, single, idx, stripStart]);

  const subjects = data ? data.meta.shipped.map((s) => String(s.subject)) : [];
  const controls = (
    <div className="demo-controls">
      <WrapSeg<string>
        label="Participants"
        options={[{ value: 'all', label: `All ${data?.meta.group.length ?? 34} (MNE)` }, ...subjects.map((s) => ({ value: s, label: `#${s}` }))]}
        value={who}
        onChange={setWho}
      />
      <WrapSeg<Ev>
        label="Response to"
        options={[
          { value: 'rare', label: 'Rare stimuli' },
          { value: 'frequent', label: 'Frequent stimuli' },
          { value: 'resp', label: 'Button presses' },
        ]}
        value={ev}
        onChange={setEv}
      />
      {who !== 'all' ? (
        <>
          <Slider label="Reject 1-s windows where Pz exceeds (peak to peak)" value={rejectPz} min={50} max={400} step={10} unit="µV" onChange={setRejectPz} />
          <Checkbox label="Also reject on the VEOG (blinks)" checked={useVeog} onChange={setUseVeog} />
          {useVeog ? <Slider label="VEOG threshold" value={rejectVeog} min={50} max={500} step={10} unit="µV" onChange={setRejectVeog} /> : null}
        </>
      ) : null}
    </div>
  );
  const sh = data && idx >= 0 ? data.meta.shipped[idx] : data?.meta.shipped[0];
  const code = sh ? (
    <CodeBlock
      title={`MNE-Python: participant ${sh.subject} from the raw recording`}
      code={overlapRealCode({ subject: sh.subject, setUrl: sh.osf_set, fdtUrl: sh.osf_fdt, rejectPz: who === 'all' ? 100 : rejectPz, rejectVeog: who !== 'all' && useVeog ? rejectVeog : null })}
    />
  ) : null;
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!view || !data)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading the continuous ERP CORE data…</p>
      </div>
    );
  const label = ev === 'resp' ? 'button presses (0 = press)' : `${ev} stimuli`;
  return (
    <div>
      {controls}
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Pz, response to {label}: {who === 'all' ? `mean of ${data.meta.group.length} participants` : `participant ${who}`}
      </div>
      <LinePlot
        x={view.tMs}
        height={240}
        xLabel={ev === 'resp' ? 'Time from the button press (ms)' : 'Time from the stimulus (ms)'}
        yLabel="µV at Pz"
        vlines={[{ x: 0 }]}
        series={[
          { y: Array.from(view.avg), color: 'var(--c-pitfall)' },
          { y: Array.from(view.dec), color: 'var(--accent)' },
        ]}
      />
      <Legend
        items={[
          { label: ev === 'resp' ? 'response-locked average' : 'stimulus-locked average', color: 'var(--c-pitfall)' },
          { label: 'deconvolved (stimulus and response modelled together)', color: 'var(--accent)' },
        ]}
      />
      <div className="demo-readout">
        <span>
          peak {ev === 'resp' ? '−200 to 300 ms' : '250–700 ms'}: average <b>{fmt(view.pa.value, 3)}</b> µV at <b>{Math.round(view.pa.time * 1000)}</b> ms, deconvolved{' '}
          <b>{fmt(view.pd.value, 3)}</b> µV at <b>{Math.round(view.pd.time * 1000)}</b> ms
        </span>
        <span>
          {who === 'all' ? 'mean ' : ''}median RT <b>{Math.round(view.extra.rt)}</b> ms; data rejected <b>{fmt(view.extra.pct, 2)}%</b>; epochs averaged <b>{Math.round(view.extra.n)}</b>
          {view.extra.vi !== null ? (
            <>
              ; noise variance of the deconvolved response ×<b>{fmt(view.extra.vi, 2)}</b>
            </>
          ) : null}
        </span>
      </div>
      {strip ? (
        <>
          <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
            Eight seconds of participant {who}’s Pz (grey) and the model’s prediction (blue): the sum of the deconvolved responses at every event
          </div>
          <LinePlot x={strip.x} height={150} xLabel="Time in the recording (s)" yLabel="µV" vlines={strip.vlines} spans={strip.spans} series={[{ y: strip.y, color: 'var(--text-muted)' }, { y: strip.pred, color: 'var(--accent)' }]} />
          <Slider label="Start of the excerpt" value={Math.min(stripStart, strip.maxStart)} min={0} max={strip.maxStart} step={2} unit="s" onChange={setStripStart} />
          <p className="demo-note" style={{ marginTop: 0 }}>
            Dashed lines: rare stimuli (blue), frequent stimuli (grey), button presses (green). Shaded: rejected windows.
          </p>
        </>
      ) : null}
      <p className="demo-note">
        Real data: ERP CORE P3 task (active visual oddball: a target letter on 20% of trials, a button press on every trial), raw recordings
        re-referenced to the mean of P9 and P10, 0.1 Hz high-pass, 128 Hz, stimulus events shifted 26 ms for the monitor delay, no ICA. Three
        predictors, fitted together to the whole recording: rare stimuli and frequent stimuli (−200 to 800 ms) and button presses (−500 to 500 ms).
        Averages skip epochs that touch a rejected window; stimulus-locked curves are baselined −200 to 0 ms, response-locked ones are not. ‘All’
        shows the mean of all {data.meta.group.length} included participants, computed with mne.stats.linear_regression_raw (Pz threshold 100 µV); the four
        single participants are recomputed in your browser and match MNE to within the 0.02 µV resolution of the shipped data.
      </p>
      {code}
    </div>
  );
}
