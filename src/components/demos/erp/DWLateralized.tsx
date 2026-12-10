/**
 * The double subtraction behind the lateralized readiness potential (LRP). Simulated
 * response-locked averages at C3 and C4 for left- and right-hand responses contain a bilateral
 * readiness potential, a motor lateralization contralateral to the hand, a hand-independent
 * hemispheric asymmetry and, optionally, a lateralized visual response tied to the stimulus side.
 */
import { useEffect, useMemo, useState } from 'react';
import { timeVector } from '../../../lib/dsp/simulate';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { add, bump, fixedNoise, ramp, scale, sub, windowMean } from './dwShared';
import { lateralizedCode } from './code/differenceWaves';

const SFREQ = 250;
const TIMES = timeVector(SFREQ, -0.8, 0.2);
const N = TIMES.length;
const WIN: [number, number] = [-0.1, 0];
const NOISE_SD = 0.25; // µV, residual noise of a grand average
const NOISE = fixedNoise(N, 4, 23).map((x) => scale(x, NOISE_SD)); // C3/C4 × left/right hand

const READY = ramp(TIMES, -0.6, 0); // slow bilateral readiness time course
const MOTOR = (() => {
  const up = ramp(TIMES, -0.35, 0);
  const down = ramp(TIMES, 0.05, 0.2);
  return Float64Array.from(up, (u, i) => u * (1 - down[i]));
})();
const VISUAL = bump(TIMES, 1, -0.3, 0.04); // the stimulus came ~300 ms before the response

type StimMode = 'balanced' | 'tied';

export default function DWLateralized() {
  const [motor, setMotor] = useState(-3);
  const [asym, setAsym] = useState(1.5);
  const [vis, setVis] = useState(-2);
  const [mode, setMode] = useState<StimMode>('balanced');
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);

  const res = useMemo(() => {
    if (!ready) return null;
    const bilateral = scale(READY, -2);
    const m = scale(MOTOR, motor);
    const h = scale(READY, asym / 2); // C3 gets −h, C4 gets +h
    const v = scale(VISUAL, vis);
    const half = scale(v, 0.5);
    // Right-hand trials: motor activity contralateral = C3. Tied mode: stimulus on the right, visual response over the left hemisphere (C3).
    const visR3 = mode === 'tied' ? v : half;
    const visR4 = mode === 'tied' ? new Float64Array(N) : half;
    const visL3 = mode === 'tied' ? new Float64Array(N) : half;
    const visL4 = mode === 'tied' ? v : half;
    const r3 = add(bilateral, m, scale(h, -1), visR3, NOISE[0]);
    const r4 = add(bilateral, h, visR4, NOISE[1]);
    const l3 = add(bilateral, scale(h, -1), visL3, NOISE[2]);
    const l4 = add(bilateral, m, h, visL4, NOISE[3]);
    const single = sub(r3, r4);
    const double = Float64Array.from({ length: N }, (_, i) => ((r3[i] - r4[i]) + (l4[i] - l3[i])) / 2);
    return {
      r3: Array.from(r3),
      r4: Array.from(r4),
      l3: Array.from(l3),
      l4: Array.from(l4),
      single: Array.from(single),
      double: Array.from(double),
      truth: Array.from(m),
      wSingle: windowMean(TIMES, single, ...WIN),
      wDouble: windowMean(TIMES, double, ...WIN),
      wTruth: windowMean(TIMES, m, ...WIN),
      vSingle: windowMean(TIMES, single, -0.35, -0.25),
      vDouble: windowMean(TIMES, double, -0.35, -0.25),
    };
  }, [motor, asym, vis, mode, ready]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Motor lateralization (contralateral to the hand)" value={motor} min={-4} max={0} step={0.5} format={(v) => `${v.toFixed(1)} µV`} onChange={setMotor} />
      <Slider label="Hemispheric asymmetry (C3 more negative than C4, both hands)" value={asym} min={-3} max={3} step={0.5} format={(v) => `${v.toFixed(1)} µV`} onChange={setAsym} />
      <Slider label="Lateralized visual response (contralateral to the stimulus)" value={vis} min={-3} max={0} step={0.5} format={(v) => `${v.toFixed(1)} µV`} onChange={setVis} />
    </div>
  );
  const seg = (
    <div style={{ marginTop: '0.6rem' }}>
      <Segmented<StimMode>
        label="Stimulus side"
        options={[
          { value: 'balanced', label: 'Counterbalanced across hands' },
          { value: 'tied', label: 'Same side as the response hand' },
        ]}
        value={mode}
        onChange={setMode}
      />
    </div>
  );
  if (!res) return <div>{controls}{seg}<p className="demo-readout">Computing…</p></div>;

  const t = Array.from(TIMES);
  const A = 'var(--accent)';
  const B = 'var(--c-pitfall)';
  const D = 'var(--c-decide)';
  const M = 'var(--text-muted)';
  const zero = t.map(() => 0);
  return (
    <div>
      {controls}
      {seg}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Response-locked averages</div>
          <LinePlot
            x={t}
            series={[
              { y: res.r3, color: A },
              { y: res.r4, color: B },
              { y: res.l3, color: A, dashed: true },
              { y: res.l4, color: B, dashed: true },
              { y: zero, color: M, dashed: true },
            ]}
            yDomain={[-8, 3]}
            xLabel="Time from response (s)"
            yLabel="Amplitude (µV)"
            vlines={[{ x: 0 }]}
            height={230}
            width={420}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: A }}>C3</span>
            <span style={{ ['--sw' as string]: B }}>C4</span>
            <span>solid: right hand, dashed: left hand</span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">Lateralization estimates</div>
          <LinePlot
            x={t}
            series={[{ y: res.single, color: B }, { y: res.double, color: D }, { y: zero, color: M, dashed: true }, { y: res.truth, color: 'var(--text)', dashed: true }]}
            yDomain={[-6, 3]}
            xLabel="Time from response (s)"
            yLabel="Amplitude (µV)"
            vlines={[{ x: 0 }]}
            spans={[{ x0: WIN[0], x1: WIN[1], color: M }]}
            height={230}
            width={420}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: B }}>C3 − C4, right hand only</span>
            <span style={{ ['--sw' as string]: D }}>LRP: contra − ipsi, averaged over hands</span>
            <span style={{ ['--sw' as string]: 'var(--text)' }}>motor lateralization (truth, dashed)</span>
          </div>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          mean −100 to 0 ms: C3 − C4 <b>{fmt(res.wSingle, 2)}</b>, LRP <b>{fmt(res.wDouble, 2)}</b>, truth <b>{fmt(res.wTruth, 2)}</b> µV
        </span>
        <span>
          mean −350 to −250 ms (visual response): C3 − C4 <b>{fmt(res.vSingle, 2)}</b>, LRP <b>{fmt(res.vDouble, 2)}</b> µV
        </span>
      </div>
      <p className="demo-note">
        Simulated grand averages, not real data. Every waveform also contains a bilateral readiness potential (−2 µV at the response) that is the
        same at C3 and C4. The visual response peaks 300 ms before the response, when the stimulus appeared on a typical trial. Positive is plotted up.
      </p>
      <CodeBlock
        code={lateralizedCode({ win: WIN })}
        title="MNE-Python: an LRP from your own epochs"
        note="The demo's averages are simulated; the code computes both estimates from response-locked mne.Epochs with left- and right-hand conditions."
      />
    </div>
  );
}
