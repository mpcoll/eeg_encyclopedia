/**
 * Real data: the same rare trials, split by response time. Fast and slow halves differ in the
 * stimulus-locked average although the stimuli and the condition are identical.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { loadErpcoreTrials, meanInWindow, type ErpcoreTrials } from '../../../lib/data/erpcore';
import { rtSplit } from '../../../lib/dsp/designPower';
import { tTestRel } from '../../../lib/dsp/stats';
import { rtSplitCode } from './code/experimentalDesign';
import { WrapSeg } from './designPlots';

type Lock = 'stimulus' | 'response';
const RESP_WIN: [number, number] = [-400, 50];

export default function EDRtSplit() {
  const [data, setData] = useState<ErpcoreTrials | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    loadErpcoreTrials('p3').then(setData, (e) => setError(String(e)));
  }, []);
  const [lock, setLock] = useState<Lock>('stimulus');
  const [stimWin, setStimWin] = useState<[number, number]>([300, 600]);
  const [respWin, setRespWin] = useState<[number, number]>([-200, 0]);

  const split = useMemo(() => {
    if (!data) return null;
    return data.subjects.map((s) => rtSplit({ trials: s.trials.rare, rt: s.rt.rare, exclude: s.flagged.rare }, data.times, RESP_WIN));
  }, [data]);

  const view = useMemo(() => {
    if (!data || !split) return null;
    const stim = lock === 'stimulus';
    const fs = data.meta.sfreq;
    const times = stim ? data.times : Float64Array.from({ length: split[0].fastResp.length }, (_, i) => RESP_WIN[0] / 1000 + i / fs);
    const fastAll = split.map((r) => (stim ? r.fastStim : r.fastResp));
    const slowAll = split.map((r) => (stim ? r.slowStim : r.slowResp));
    const ga = (xs: Float64Array[]) => {
      const o = new Float64Array(times.length);
      for (const x of xs) for (let t = 0; t < o.length; t++) o[t] += x[t] / xs.length;
      return o;
    };
    const win = stim ? stimWin : respWin;
    const a = fastAll.map((x) => meanInWindow(x, times, win));
    const b = slowAll.map((x) => meanInWindow(x, times, win));
    const tt = tTestRel(a, b);
    const gf = ga(fastAll);
    const gs = ga(slowAll);
    const peak = (g: Float64Array) => {
      let k = -1;
      for (let i = 0; i < g.length; i++) if ((!stim || times[i] >= 0.2 - 1e-9) && (k < 0 || g[i] > g[k])) k = i;
      return { lat: times[k] * 1000, amp: g[k] };
    };
    const mean = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length;
    return {
      tMs: Array.from(times, (t) => t * 1000),
      gf,
      gs,
      a: mean(a),
      b: mean(b),
      tt,
      pf: peak(gf),
      ps: peak(gs),
      rtF: mean(split.map((r) => r.rtFast)),
      rtS: mean(split.map((r) => r.rtSlow)),
      nHalf: mean(split.map((r) => r.nPerHalf)),
      win,
    };
  }, [data, split, lock, stimWin, respWin]);

  const stim = lock === 'stimulus';
  const win = stim ? stimWin : respWin;
  const setWin = stim ? setStimWin : setRespWin;
  const range: [number, number] = stim ? [-200, 800] : [RESP_WIN[0], RESP_WIN[1]];
  const controls = (
    <div className="demo-controls">
      <WrapSeg<Lock>
        label="Time-locked to"
        options={[
          { value: 'stimulus', label: 'Stimulus' },
          { value: 'response', label: 'Response' },
        ]}
        value={lock}
        onChange={setLock}
      />
      <Slider label="Window start (ms)" value={win[0]} min={range[0]} max={win[1] - 50} step={10} onChange={(v) => setWin([v, win[1]])} />
      <Slider label="Window end (ms)" value={win[1]} min={win[0] + 50} max={range[1]} step={10} onChange={(v) => setWin([win[0], v])} />
    </div>
  );
  const code = (
    <CodeBlock
      title="MNE-Python equivalent (all participants)"
      code={rtSplitCode({ subjects: data ? data.subjects.map((s) => s.subject) : [1], win: stimWin, respWin: RESP_WIN })}
    />
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!view)
    return (
      <div>
        {controls}
        <p className="demo-readout">Loading ERP CORE trials…</p>
        {code}
      </div>
    );
  const F = 'var(--accent)';
  const S = 'var(--c-pitfall)';
  return (
    <div>
      {controls}
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Rare trials at Pz, grand average of {split?.length} participants, {stim ? 'stimulus-locked' : 'response-locked (0 = button press)'}
      </div>
      <LinePlot
        x={view.tMs}
        height={230}
        xLabel={stim ? 'Time from the stimulus (ms)' : 'Time from the response (ms)'}
        yLabel="µV at Pz"
        yDomain={[-4, 18]}
        spans={[{ x0: win[0], x1: win[1], color: 'var(--text-muted)' }]}
        vlines={[{ x: 0 }]}
        series={[
          { y: Array.from(view.gf), color: F },
          { y: Array.from(view.gs), color: S },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: F }}>fast half (median RT {fmt(view.rtF, 2)} ms)</span>
        <span style={{ ['--sw' as string]: S }}>slow half (median RT {fmt(view.rtS, 2)} ms)</span>
      </div>
      <div className="demo-readout">
        <span>
          mean {win[0]} to {win[1]} ms: fast <b>{fmt(view.a, 3)}</b> µV, slow <b>{fmt(view.b, 3)}</b> µV, t({view.tt.df}) = <b>{fmt(view.tt.t, 2)}</b>, p ={' '}
          <b>{view.tt.p < 0.001 ? '< .001' : fmt(view.tt.p, 2)}</b>
        </span>
        <span>
          peak{stim ? ' after 200 ms' : ''}: fast <b>{fmt(view.pf.amp, 3)}</b> µV at <b>{Math.round(view.pf.lat)}</b> ms, slow <b>{fmt(view.ps.amp, 3)}</b> µV at{' '}
          <b>{Math.round(view.ps.lat)}</b> ms
        </span>
      </div>
      <p className="demo-note">
        Each participant’s artifact-free rare trials with a response between about {-RESP_WIN[0] - 200} and {800 - RESP_WIN[1]} ms (so that the
        response-locked epoch from {RESP_WIN[0]} to +{RESP_WIN[1]} ms fits in the recording) are sorted by response time and split into the fastest
        and the slowest half (on average {Math.round(view.nHalf)} trials each); both analyses use the same trials. The window mean uses the samples
        nearest to its edges; the test is a paired t-test across participants.
      </p>
      {code}
    </div>
  );
}
