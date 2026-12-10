/**
 * Two trigger codes, the stim channel an amplifier records from them, and what mne.find_events()
 * makes of it.
 */
import { useMemo, useState } from 'react';
import { Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { findEvents, lineSteps, sampleStim, type CodeSpec, type Consecutive } from '../../../lib/dsp/triggers';
import { StepPlot, WrapSeg } from './designPlots';
import { stimChannelCode } from './code/triggersTiming';

type Fs = '128' | '256' | '512' | '1024' | '2048';
type Src = 'port' | 'or';
type Cons = 'increasing' | 'true' | 'false';
const T0 = 10;
const LEN_MS = 80;

export default function TTStimChannel() {
  const [fsS, setFs] = useState<Fs>('512');
  const [width, setWidth] = useState(5);
  const [gap, setGap] = useState(20);
  const [codeA, setCodeA] = useState(12);
  const [codeB, setCodeB] = useState(4);
  const [src, setSrc] = useState<Src>('port');
  const [phase, setPhase] = useState(0);
  const [cons, setCons] = useState<Cons>('increasing');
  const [minDur, setMinDur] = useState(0);
  const [shortest, setShortest] = useState<'2' | '1'>('2');
  const fs = Number(fsS);

  const sim = useMemo(() => {
    const codes: CodeSpec[] = [
      { t: T0, code: codeA, width },
      { t: T0 + gap, code: codeB, width, source: src },
    ];
    const n = Math.round(fs * (LEN_MS / 1000));
    const { stim, tMs } = sampleStim(codes, fs, n, phase);
    const line = lineSteps(codes, 0, LEN_MS);
    const consecutive: Consecutive = cons === 'increasing' ? 'increasing' : cons === 'true';
    const res = findEvents(stim, fs, { consecutive, minDuration: minDur / 1000, shortestEvent: Number(shortest) });
    return { stim, tMs, line, res, consecutive };
  }, [fs, width, gap, codeA, codeB, src, phase, cons, minDur, shortest]);

  const intended = [
    { t: T0, code: codeA },
    { t: T0 + gap, code: codeB },
  ];
  const found = sim.res.events.map(([s, , v]) => ({ t: ((s + phase) / fs) * 1000, code: v }));
  let verdict: string;
  if (sim.res.error) verdict = 'find_events raises an error (shortest_event): no events returned';
  else if (found.length === 2 && found[0].code === codeA && found[1].code === codeB) verdict = 'both codes recovered';
  else {
    const vals = found.map((f) => f.code);
    const parts: string[] = [];
    if (!vals.includes(codeA)) parts.push(`code ${codeA} lost`);
    if (!vals.includes(codeB) || (codeA === codeB && vals.length < 2)) parts.push(`code ${codeB} lost`);
    const strange = vals.filter((v) => v !== codeA && v !== codeB);
    if (strange.length) parts.push(`unexpected code${strange.length > 1 ? 's' : ''} ${strange.join(', ')}`);
    if (vals.length > 2) parts.push(`${vals.length} events instead of 2`);
    verdict = parts.length ? parts.join('; ') : `${vals.length} events found`;
  }
  const yMax = Math.max(16, codeA | codeB, codeA, codeB) * 1.1;
  const dots = Array.from(sim.stim, (v, k) => ({ x: sim.tMs[k], y: v, color: 'var(--accent)' }));
  // sampled channel drawn as a step function from each sample
  const sampled = { x: Array.from(sim.tMs), y: Array.from(sim.stim), color: 'var(--accent)', width: 1.2 };

  const controls = (
    <div className="demo-controls">
      <WrapSeg<Fs>
        label="Sampling rate (Hz)"
        options={(['128', '256', '512', '1024', '2048'] as Fs[]).map((v) => ({ value: v, label: v }))}
        value={fsS}
        onChange={setFs}
      />
      <Slider label="Pulse width (ms)" value={width} min={0.5} max={20} step={0.5} onChange={setWidth} />
      <Slider label="Second code after (ms)" value={gap} min={0} max={40} step={0.5} onChange={setGap} />
      <Slider label="First code" value={codeA} min={1} max={255} step={1} onChange={setCodeA} />
      <Slider label="Second code" value={codeB} min={1} max={255} step={1} onChange={setCodeB} />
      <WrapSeg<Src>
        label="Second code comes from"
        options={[
          { value: 'port', label: 'The same port' },
          { value: 'or', label: 'Other lines (OR)' },
        ]}
        value={src}
        onChange={setSrc}
      />
      <Slider label="First sample after 0 ms (fraction of a sample)" value={phase} min={0} max={0.95} step={0.05} onChange={setPhase} />
      <WrapSeg<Cons>
        label="find_events: consecutive"
        options={[
          { value: 'increasing', label: "'increasing'" },
          { value: 'true', label: 'True' },
          { value: 'false', label: 'False' },
        ]}
        value={cons}
        onChange={setCons}
      />
      <Slider label="find_events: min_duration (ms)" value={minDur} min={0} max={10} step={1} onChange={setMinDur} />
      <WrapSeg<'2' | '1'>
        label="find_events: shortest_event (samples)"
        options={[
          { value: '2', label: '2 (default)' },
          { value: '1', label: '1' },
        ]}
        value={shortest}
        onChange={setShortest}
      />
    </div>
  );

  return (
    <div>
      {controls}
      <div className="demo-panel-title" style={{ marginTop: '0.8rem' }}>
        Trigger input (grey) and the stim channel sampled at {fs} Hz (dots)
      </div>
      <StepPlot
        traces={[{ x: sim.line.t, y: sim.line.v, color: 'var(--text-muted)', width: 2.2 }, sampled]}
        dots={dots}
        xDomain={[0, LEN_MS]}
        yDomain={[0, yMax]}
        height={220}
        xLabel="Time (ms)"
        yLabel="code"
        vlines={found.map((f) => ({ x: f.t, label: String(f.code), color: 'var(--c-pitfall)' }))}
        ariaLabel="Trigger input and sampled stim channel"
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>trigger input (what was sent)</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>stim channel (what was recorded)</span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>events found by find_events</span>
      </div>
      <div className="demo-readout">
        <span>
          sent: {intended.map((c) => `${c.code} at ${c.t} ms`).join(', ')}
        </span>
        <span>
          found:{' '}
          <b>
            {sim.res.error
              ? 'ValueError'
              : found.length
                ? sim.res.events.map(([s, pre, v]) => `${v} (from ${pre}) at sample ${s}`).join(', ')
                : 'nothing'}
          </b>
        </span>
        <span>
          verdict: <b>{verdict}</b>
        </span>
      </div>
      {sim.res.error && <p className="demo-note">MNE: “{sim.res.error}”</p>}
      <p className="demo-note">
        Model: a parallel-port-like output where each write sets all lines at once and the last write wins (write the code, wait for the pulse width,
        write 0). ‘Other lines (OR)’ puts the second code on separate lines, as a response box wired into the same trigger input would, so the two
        codes add up bit by bit while they overlap. The amplifier reads the lines at each sample instant. The events are what MNE-Python 1.13’s
        find_events() returns for this stim channel (output='onset'); the code below runs it on the same values.
      </p>
      <CodeBlock
        title="Run find_events on this stim channel"
        code={stimChannelCode({ stim: sim.stim, fs, consecutive: sim.consecutive, minDurationMs: minDur, shortestEvent: Number(shortest) })}
      />
    </div>
  );
}
