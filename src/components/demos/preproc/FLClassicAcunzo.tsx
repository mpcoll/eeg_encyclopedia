/**
 * Classic result (Acunzo et al., 2012), simulated: two conditions differ only in a late positive
 * component; a non-causal high-pass filter spreads part of that difference into the early,
 * C1/P1 time range, where the conditions are in fact identical.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { SFREQ, filterErp, meanIn, peakIn, type ErpComponent, type FilterSpec } from './flShared';
import { filterCall } from './code/filtering';

const HP: (number | null)[] = [null, 0.01, 0.1, 0.3, 0.5, 1, 2];
const EARLY: ErpComponent[] = [
  { name: 'C1', lat: 75, amp: -1.5, sd: 12 },
  { name: 'P1', lat: 110, amp: 2.5, sd: 14 },
  { name: 'N1', lat: 170, amp: -3, sd: 18 },
];
const late = (amp: number): ErpComponent => ({ name: 'LPP', lat: 500, amp, sd: 150 });
const A = [...EARLY, late(3)];
const B = [...EARLY, late(7)];
const T0 = -0.3;
const T1 = 1.2;

function code(spec: FilterSpec): string {
  return `import numpy as np
import mne

sfreq = ${SFREQ}
def erp(t_ms, late_amp):
    comps = [(75, -1.5, 12), (110, 2.5, 14), (170, -3.0, 18), (500, late_amp, 150)]
    return sum(a * np.exp(-0.5 * ((t_ms - lat) / sd) ** 2) for lat, a, sd in comps)

t = np.arange(-100 * sfreq, 300 * sfreq) / sfreq
x = np.vstack([erp(t * 1000, 3.0), erp(t * 1000, 7.0)]) * 1e-6  # conditions A and B
raw = mne.io.RawArray(x, mne.create_info(["A", "B"], sfreq, "eeg"), verbose=False)
${filterCall(spec)}

a, b = raw.get_data() * 1e6
d = b - a
def mean_in(y, t0, t1):
    return y[(t >= t0) & (t <= t1)].mean()
print(f"B - A, 60-100 ms (C1): {mean_in(d, 0.060, 0.100):.2f} µV")
print(f"B - A, 300-700 ms: {mean_in(d, 0.300, 0.700):.2f} µV")
print(f"B - A, -200-0 ms (baseline): {mean_in(d, -0.200, 0.0):.2f} µV")
`;
}

/** Readout value: three significant digits, and 0 below 0.005 µV. */
const v2 = (v: number) => (Math.abs(v) < 0.005 ? '0' : fmt(v, 2));

export default function FLClassicAcunzo() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [hpIdx, setHpIdx] = useState(5); // 1 Hz
  const [phase, setPhase] = useState<'zero' | 'causal'>('zero');
  const hp = HP[hpIdx];
  const spec: FilterSpec = useMemo(() => ({ lFreq: hp, hFreq: null, design: 'fir', phase }), [hp, phase]);
  const res = useMemo(() => {
    if (!ready) return null;
    const ra = filterErp(spec, A, T0, T1);
    const rb = filterErp(spec, B, T0, T1);
    const ms = ra.t.map((v) => v * 1000);
    const d = rb.y.map((v, i) => v - ra.y[i]);
    const dt = rb.truth.map((v, i) => v - ra.truth[i]);
    return {
      ms,
      a: ra.y,
      b: rb.y,
      d,
      dt,
      c1: meanIn(ms, d, 60, 100),
      c1t: meanIn(ms, dt, 60, 100),
      lateD: meanIn(ms, d, 300, 700),
      lateT: meanIn(ms, dt, 300, 700),
      base: meanIn(ms, d, -200, 0),
      early: peakIn(ms, d, 0, 250, -1),
    };
  }, [ready, spec]);

  const controls = (
    <div className="demo-controls">
      <Slider label="High-pass cutoff" value={hpIdx} min={0} max={HP.length - 1} format={(i) => (HP[i] == null ? 'none' : `${HP[i]} Hz`)} onChange={setHpIdx} />
      <Segmented
        label="Phase"
        value={phase}
        onChange={setPhase}
        options={[
          { value: 'zero', label: 'Zero-phase (non-causal)' },
          { value: 'causal', label: 'Causal' },
        ]}
      />
    </div>
  );
  const cb = <CodeBlock code={code(spec)} />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {cb}
      </div>
    );
  return (
    <div>
      {controls}
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">Conditions A and B, filtered</div>
          <LinePlot
            x={res.ms}
            xDomain={[T0 * 1000, T1 * 1000]}
            yDomain={[-5, 9]}
            width={400}
            height={240}
            xLabel="Time (ms)"
            yLabel="µV"
            vlines={[{ x: 0 }]}
            spans={[{ x0: 60, x1: 100, label: 'C1', color: 'var(--c-pitfall)' }]}
            series={[
              { y: res.a, color: 'var(--accent)' },
              { y: res.b, color: 'var(--c-decide)' },
            ]}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>A</span>
            <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>B (larger late positivity)</span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">Difference B − A</div>
          <LinePlot
            x={res.ms}
            xDomain={[T0 * 1000, T1 * 1000]}
            yDomain={[-1.5, 4.5]}
            width={400}
            height={240}
            xLabel="Time (ms)"
            yLabel="µV"
            vlines={[{ x: 0 }]}
            spans={[{ x0: 60, x1: 100, label: 'C1', color: 'var(--c-pitfall)' }]}
            series={[
              { y: res.dt, color: 'var(--text-muted)', dashed: true },
              { y: res.d, color: 'var(--c-pitfall)' },
            ]}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>true difference</span>
            <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>after filtering</span>
          </div>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          B − A in the C1 window (60–100 ms): <b>{v2(res.c1)}</b> µV (true {fmt(res.c1t, 2)})
        </span>
        <span>
          most negative 0–250 ms: <b>{v2(res.early.amp)}</b> µV at {Math.round(res.early.lat)} ms
        </span>
        <span>
          300–700 ms: <b>{v2(res.lateD)}</b> µV (true {v2(res.lateT)})
        </span>
        <span>
          baseline (−200–0 ms): <b>{v2(res.base)}</b> µV
        </span>
      </div>
      {cb}
    </div>
  );
}
