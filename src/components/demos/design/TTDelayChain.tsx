/**
 * From trigger to light: the delay chain of a frame-based display, the distribution of
 * trigger-to-light delays over trials, and what it does to a trigger-locked visual ERP.
 */
import { useMemo, useState } from 'react';
import { Checkbox, LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { averageWithDelays, meanSd, peakIn, simulateDelays, visualErp, type ChainParams, type TriggerMode } from '../../../lib/dsp/displayTiming';
import { Histogram, WrapSeg } from './designPlots';
import { delayChainCode } from './code/triggersTiming';

type Preset = 'lab' | 'before' | 'mac' | 'slow' | 'busy';
type Hz = '60' | '120' | '144' | '240';
type Corr = 'none' | 'mean' | 'photodiode';
const N_TRIALS = 500;

const PRESETS: Record<Preset, ChainParams> = {
  lab: { refreshHz: 60, trigger: 'afterFlip', displayLagMs: 4, position: 0, triggerJitterMs: 0.3, extraFrame: false, dropProb: 0 },
  before: { refreshHz: 60, trigger: 'beforeFlip', displayLagMs: 4, position: 0, triggerJitterMs: 0.3, extraFrame: false, dropProb: 0 },
  mac: { refreshHz: 60, trigger: 'afterFlip', displayLagMs: 4, position: 0, triggerJitterMs: 0.3, extraFrame: true, dropProb: 0 },
  slow: { refreshHz: 60, trigger: 'afterFlip', displayLagMs: 26, position: 0.5, triggerJitterMs: 0.3, extraFrame: false, dropProb: 0 },
  busy: { refreshHz: 60, trigger: 'beforeFlip', displayLagMs: 4, position: 0, triggerJitterMs: 2, extraFrame: false, dropProb: 0.1 },
};

export default function TTDelayChain() {
  const [preset, setPreset] = useState<Preset>('lab');
  const [p, setP] = useState<ChainParams>(PRESETS.lab);
  const [corr, setCorr] = useState<Corr>('none');
  const set = <K extends keyof ChainParams>(k: K, v: ChainParams[K]) => setP((q) => ({ ...q, [k]: v }));
  const choose = (v: Preset) => {
    setPreset(v);
    setP(PRESETS[v]);
  };

  const sim = useMemo(() => {
    const delays = simulateDelays(p, N_TRIALS, 1);
    const st = meanSd(delays);
    let lo = Infinity;
    let hi = -Infinity;
    for (const d of delays) {
      lo = Math.min(lo, d);
      hi = Math.max(hi, d);
    }
    const t = Array.from({ length: 351 }, (_, i) => i - 50);
    const truth = t.map(visualErp);
    const avg = corr === 'photodiode' ? Float64Array.from(truth) : averageWithDelays(t, delays, corr === 'mean' ? st.mean : 0);
    return {
      delays,
      st,
      lo,
      hi,
      t,
      truth,
      avg,
      p1: peakIn(t, avg, 30, 200),
      n1: peakIn(t, avg, 100, 280, -1),
      p1True: peakIn(t, truth, 30, 200),
      n1True: peakIn(t, truth, 100, 280, -1),
    };
  }, [p, corr]);

  const xMax = Math.max(40, Math.ceil((sim.hi + 3) / 10) * 10);
  const controls = (
    <div className="demo-controls">
      <WrapSeg<Preset>
        label="Start from"
        options={[
          { value: 'lab', label: 'Trigger at flip' },
          { value: 'before', label: 'Trigger before flip' },
          { value: 'mac', label: 'Extra frame' },
          { value: 'slow', label: 'Slow monitor' },
          { value: 'busy', label: 'Busy computer' },
        ]}
        value={preset}
        onChange={choose}
      />
      <WrapSeg<Hz>
        label="Refresh rate (Hz)"
        options={(['60', '120', '144', '240'] as Hz[]).map((v) => ({ value: v, label: v }))}
        value={String(p.refreshHz) as Hz}
        onChange={(v) => set('refreshHz', Number(v))}
      />
      <WrapSeg<TriggerMode>
        label="Trigger sent"
        options={[
          { value: 'afterFlip', label: 'When the flip returns' },
          { value: 'beforeFlip', label: 'When drawing' },
        ]}
        value={p.trigger}
        onChange={(v) => set('trigger', v)}
      />
      <Slider label="Display lag (ms)" value={p.displayLagMs} min={0} max={50} step={1} onChange={(v) => set('displayLagMs', v)} />
      <Slider label="Stimulus position (0 = top, 1 = bottom)" value={p.position} min={0} max={1} step={0.05} onChange={(v) => set('position', v)} />
      <Slider label="Trigger latency jitter, SD (ms)" value={p.triggerJitterMs} min={0} max={5} step={0.1} onChange={(v) => set('triggerJitterMs', v)} />
      <Slider label="Dropped frames (%)" value={Math.round(p.dropProb * 100)} min={0} max={30} step={1} onChange={(v) => set('dropProb', v / 100)} />
      <Checkbox label="Compositor adds one frame" checked={p.extraFrame} onChange={(v) => set('extraFrame', v)} />
      <WrapSeg<Corr>
        label="Correction"
        options={[
          { value: 'none', label: 'None' },
          { value: 'mean', label: 'Shift by mean delay' },
          { value: 'photodiode', label: 'Photodiode onsets' },
        ]}
        value={corr}
        onChange={setCorr}
      />
    </div>
  );
  const A = 'var(--accent)';
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Trigger-to-light delay, {N_TRIALS} trials</div>
          <Histogram
            values={sim.delays}
            binWidth={0.5}
            xDomain={[0, xMax]}
            xLabel="Delay (ms)"
            vlines={[{ x: sim.st.mean, label: 'mean' }]}
            ariaLabel="Histogram of trigger-to-light delays"
          />
        </div>
        <div>
          <div className="demo-panel-title">Trigger-locked average of a visual P1–N1</div>
          <LinePlot
            x={sim.t}
            width={400}
            height={200}
            xLabel="Time from the trigger (ms)"
            yLabel="µV"
            yDomain={[-7, 6]}
            vlines={[{ x: 0 }]}
            series={[
              { y: sim.truth, color: 'var(--text)', dashed: true },
              { y: Array.from(sim.avg), color: A },
            ]}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--text)' }}>time-locked to the light (dashed)</span>
            <span style={{ ['--sw' as string]: A }}>time-locked to the trigger</span>
          </div>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          delay mean <b>{fmt(sim.st.mean, 2)}</b> ms (accuracy), SD <b>{fmt(sim.st.sd, 2)}</b> ms (precision), range {fmt(sim.lo, 2)}–{fmt(sim.hi, 2)} ms
        </span>
        <span>
          P1 <b>{fmt(sim.p1.amp, 2)}</b> µV at <b>{sim.p1.lat}</b> ms (true {fmt(sim.p1True.amp, 2)} µV at {sim.p1True.lat} ms)
        </span>
        <span>
          N1 <b>{fmt(sim.n1.amp, 2)}</b> µV at <b>{sim.n1.lat}</b> ms (true {fmt(sim.n1True.amp, 2)} µV at {sim.n1True.lat} ms)
        </span>
      </div>
      <p className="demo-note">
        Simulated. On each trial the program asks for the stimulus at a random point in the refresh cycle; the new frame is shown at the next
        vertical blank (later if a frame is dropped), the screen is drawn from top to bottom over one frame, and the display adds a constant lag
        (input lag plus pixel response). The trigger goes out either as the stimulus is drawn, before the program waits for the flip, or when the
        flip returns, plus a small software and port latency. The P1–N1 is a schematic waveform (P1 5 µV at 100 ms, N1 −6 µV at 165 ms after the
        light); averaging over the delays smears it. Photodiode onsets realign every trial to the light.
      </p>
      <CodeBlock title="The same simulation with NumPy" code={delayChainCode({ ...p, correction: corr })} />
    </div>
  );
}
