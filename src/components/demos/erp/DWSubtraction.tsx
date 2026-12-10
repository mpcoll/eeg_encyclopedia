/**
 * What a difference wave recovers. Two simulated conditions share sensory components (P1, N1, P2
 * and a slow positivity); condition A adds a specific negativity around 200 ms. The difference
 * A − B recovers that component when everything else is identical, and produces a spurious one
 * when a shared component changes latency or amplitude between conditions.
 */
import { useEffect, useMemo, useState } from 'react';
import { timeVector } from '../../../lib/dsp/simulate';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { add, bump, extremum, fixedNoise, scale, sub, windowMean, windowSd } from './dwShared';
import { subtractionCode } from './code/differenceWaves';

const SFREQ = 250;
const TIMES = timeVector(SFREQ, -0.2, 0.8);
const N = TIMES.length;
const TRIAL_SD = 6; // µV, single-trial noise (pink)
const SPEC = { center: 0.2, width: 0.035 };
const N1 = { amp: -5, center: 0.17, width: 0.025 };
const WIN: [number, number] = [0.15, 0.25];
const BASE: [number, number] = [-0.2, 0];
const [NOISE_A, NOISE_B] = fixedNoise(N, 2, 25);

/** Subtract the mean of the baseline period, as for any ERP. */
const baselined = (x: Float64Array) => {
  const m = windowMean(TIMES, x, ...BASE);
  return x.map((v) => v - m);
};

const SHARED_REST = add(bump(TIMES, 2, 0.1, 0.02), bump(TIMES, 3, 0.25, 0.04), bump(TIMES, 2, 0.4, 0.12));

export default function DWSubtraction() {
  const [spec, setSpec] = useState(-2);
  const [shift, setShift] = useState(0);
  const [gain, setGain] = useState(0);
  const [trials, setTrials] = useState(200);
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);

  const res = useMemo(() => {
    if (!ready) return null;
    const sd = TRIAL_SD / Math.sqrt(trials);
    const n1B = bump(TIMES, N1.amp, N1.center, N1.width);
    const n1A = bump(TIMES, N1.amp * (1 + gain / 100), N1.center + shift / 1000, N1.width);
    const specific = bump(TIMES, spec, SPEC.center, SPEC.width);
    const a = baselined(add(SHARED_REST, n1A, specific, scale(NOISE_A, sd)));
    const b = baselined(add(SHARED_REST, n1B, scale(NOISE_B, sd)));
    const diff = sub(a, b);
    const peak = extremum(TIMES, diff, 0.1, 0.35, -1);
    const peakPos = extremum(TIMES, diff, 0.1, 0.35, 1);
    return {
      a: Array.from(a),
      b: Array.from(b),
      diff: Array.from(diff),
      specific: Array.from(specific),
      peak,
      peakPos,
      winDiff: windowMean(TIMES, diff, ...WIN),
      winTrue: windowMean(TIMES, specific, ...WIN),
      sdA: windowSd(TIMES, a, ...BASE),
      sdB: windowSd(TIMES, b, ...BASE),
      sdD: windowSd(TIMES, diff, ...BASE),
    };
  }, [spec, shift, gain, trials, ready]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Specific component in A (true difference)" value={spec} min={-4} max={0} step={0.5} format={(v) => `${v.toFixed(1)} µV`} onChange={setSpec} />
      <Slider label="N1 latency in A, relative to B" value={shift} min={0} max={30} step={5} format={(v) => `+${v} ms`} onChange={setShift} />
      <Slider label="N1 amplitude in A, relative to B" value={gain} min={-30} max={30} step={5} format={(v) => `${v > 0 ? '+' : ''}${v}%`} onChange={setGain} />
      <Slider label="Trials per condition" value={trials} min={20} max={400} step={10} onChange={setTrials} />
    </div>
  );
  if (!res) return <div>{controls}<p className="demo-readout">Computing…</p></div>;

  const t = Array.from(TIMES);
  const A = 'var(--accent)';
  const B = 'var(--c-pitfall)';
  const D = 'var(--c-decide)';
  const M = 'var(--text-muted)';
  const zero = t.map(() => 0);
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Parent waveforms</div>
          <LinePlot x={t} series={[{ y: res.a, color: A }, { y: res.b, color: B }, { y: zero, color: M, dashed: true }]} yDomain={[-8, 6]} xLabel="Time (s)" yLabel="Amplitude (µV)" vlines={[{ x: 0 }]} height={230} width={420} />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: A }}>condition A (e.g. deviant)</span>
            <span style={{ ['--sw' as string]: B }}>condition B (e.g. standard)</span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">Difference wave A − B</div>
          <LinePlot x={t} series={[{ y: res.diff, color: D }, { y: zero, color: M, dashed: true }, { y: res.specific, color: 'var(--text)', dashed: true }]} yDomain={[-5, 3]} xLabel="Time (s)" yLabel="Amplitude (µV)" vlines={[{ x: 0 }]} spans={[{ x0: WIN[0], x1: WIN[1], color: M }]} height={230} width={420} />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: D }}>A − B</span>
            <span style={{ ['--sw' as string]: 'var(--text)' }}>the specific component (truth, dashed)</span>
          </div>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          A − B, 100–350 ms: most negative <b>{fmt(res.peak.v, 2)}</b> µV at <b>{Math.round(res.peak.t * 1000)}</b> ms, most positive{' '}
          <b>{fmt(res.peakPos.v, 2)}</b> µV at <b>{Math.round(res.peakPos.t * 1000)}</b> ms
        </span>
        <span>
          mean {WIN[0] * 1000}–{WIN[1] * 1000} ms: A − B <b>{fmt(res.winDiff, 2)}</b> µV, truth <b>{fmt(res.winTrue, 2)}</b> µV
        </span>
        <span>
          baseline noise (SD): A <b>{res.sdA.toFixed(2)}</b>, B <b>{res.sdB.toFixed(2)}</b>, A − B <b>{res.sdD.toFixed(2)}</b> µV
        </span>
      </div>
      <p className="demo-note">
        Simulated averages, not real data. Both conditions contain the same P1, N1, P2 and slow positivity, plus pink noise of {TRIAL_SD} µV per trial
        divided by √(trials). Condition A adds a negativity peaking at 200 ms. Positive is plotted up.
      </p>
      <CodeBlock
        code={subtractionCode({ win: WIN })}
        title="MNE-Python: a difference wave from your own epochs"
        note="The demo's averages are simulated; the code builds the same difference wave and noise estimates from two conditions of an mne.Epochs object."
      />
    </div>
  );
}
