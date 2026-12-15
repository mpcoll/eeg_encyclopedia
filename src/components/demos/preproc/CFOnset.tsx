/**
 * Classic result (VanRullen, 2011; Rousselet, 2012), simulated: when does an effect start after
 * filtering? A difference between conditions that starts between 150 and 180 ms (a ramp in the
 * average) is filtered with several designs, and its onset is measured as in an ERP study.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, fmt, seriesColors } from '../ui';
import CodeBlock from '../CodeBlock';
import { SFREQ, applyZeroPadded, build, specLabel, tailSamples, type FilterSpec } from './flShared';
import { onsetCode } from './code/filtering';

const DESIGNS: FilterSpec[] = [
  { lFreq: null, hFreq: 30, design: 'fir', phase: 'zero' },
  { lFreq: null, hFreq: 30, design: 'fir', phase: 'causal' },
  { lFreq: null, hFreq: 30, design: 'iir', phase: 'zero', order: 4 },
  { lFreq: null, hFreq: 30, design: 'iir', phase: 'causal', order: 4 },
  { lFreq: null, hFreq: 10, design: 'fir', phase: 'zero' },
  { lFreq: 0.1, hFreq: null, design: 'fir', phase: 'zero' },
  { lFreq: 1, hFreq: null, design: 'fir', phase: 'zero' },
  { lFreq: 1, hFreq: null, design: 'fir', phase: 'causal' },
];
const ONSETS = Array.from({ length: 31 }, (_, i) => 0.15 + (0.03 * i) / 30);
const DUR = 0.33;

/** The average of 31 trials whose 1 µV effect starts at 150, 151, … 180 ms and lasts 330 ms. */
function effectAt(t: number) {
  let n = 0;
  for (const o of ONSETS) if (t >= o && t < o + DUR) n++;
  return n / ONSETS.length;
}

interface Measures {
  on10: number;
  on50: number;
  peak: number;
  peakAt: number;
  pre: number;
}

function measure(ms: number[], y: number[]): Measures {
  let on10 = NaN;
  let on50 = NaN;
  let peak = -Infinity;
  let peakAt = NaN;
  let pre = 0;
  for (let i = 0; i < ms.length; i++) {
    if (ms[i] < -200) continue;
    if (Number.isNaN(on10) && y[i] >= 0.1) on10 = ms[i];
    if (Number.isNaN(on50) && y[i] >= 0.5) on50 = ms[i];
    if (y[i] > peak) {
      peak = y[i];
      peakAt = ms[i];
    }
    if (ms[i] < 150 && Math.abs(y[i]) > Math.abs(pre)) pre = y[i];
  }
  return { on10, on50, peak, peakAt, pre };
}

function run(spec: FilterSpec | null) {
  const b = spec ? build(spec) : null;
  const tail = b ? tailSamples(b) / SFREQ : 0;
  const pad = Math.min(tail, 600) + 2;
  const n0 = Math.round(-pad * SFREQ);
  const n1 = Math.round((1 + pad) * SFREQ);
  const x = new Float64Array(n1 - n0 + 1);
  for (let i = 0; i < x.length; i++) x[i] = effectAt((n0 + i) / SFREQ);
  const y = b ? applyZeroPadded(b, x) : x;
  const a = Math.round(-0.3 * SFREQ) - n0;
  const e = Math.round(0.8 * SFREQ) - n0;
  const ms: number[] = [];
  const out: number[] = [];
  for (let i = a; i <= e; i++) {
    ms.push(((n0 + i) / SFREQ) * 1000);
    out.push(y[i]);
  }
  return { ms, y: out };
}

export default function CFOnset() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [sel, setSel] = useState(0);
  const res = useMemo(() => {
    if (!ready) return null;
    const truth = run(null);
    const rows = DESIGNS.map((s) => {
      const r = run(s);
      return { s, ...r, m: measure(r.ms, r.y) };
    });
    return { truth, t: measure(truth.ms, truth.y), rows };
  }, [ready]);

  const code = <CodeBlock code={onsetCode(DESIGNS, SFREQ)} note="All eight designs, each on a fresh copy of the simulated recording." />;
  if (!res)
    return (
      <div>
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );
  const r = res.rows[sel];
  const d = (a: number, b: number) => {
    if (!Number.isFinite(a)) return 'never';
    const v = Math.round(a - b);
    return `${Math.round(a)} (${v > 0 ? '+' : ''}${v})`;
  };
  return (
    <div>
      <LinePlot
        x={res.truth.ms}
        xDomain={[-100, 600]}
        yDomain={[-0.4, 1.2]}
        height={250}
        xLabel="Time (ms)"
        yLabel="Effect (µV)"
        vlines={[{ x: 0 }, { x: 150, color: 'var(--text-muted)' }]}
        series={[
          { y: res.truth.y, color: 'var(--text-muted)', dashed: true },
          { y: r.y, color: seriesColors[1] },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>true effect (simulated): starts at 150–180 ms</span>
        <span style={{ ['--sw' as string]: seriesColors[1] }}>{specLabel(r.s)}</span>
      </div>
      <p className="demo-note">Pick the design to plot in the first column. Onsets are the first time the effect reaches 10% or 50% of its true size (0.1 and 0.5 µV); the change from the unfiltered effect is in brackets.</p>
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th></th>
              <th>Design</th>
              <th>10% onset (ms)</th>
              <th>50% onset (ms)</th>
              <th>Largest value before 150 ms (µV)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td></td>
              <td>No filter</td>
              <td>{Math.round(res.t.on10)}</td>
              <td>{Math.round(res.t.on50)}</td>
              <td>0</td>
            </tr>
            {res.rows.map((row, i) => (
              <tr key={i}>
                <td>
                  <input type="radio" name="cf-onset" aria-label={`plot ${specLabel(row.s)}`} checked={sel === i} onChange={() => setSel(i)} />
                </td>
                <td>{specLabel(row.s)}</td>
                <td>{d(row.m.on10, res.t.on10)}</td>
                <td>{d(row.m.on50, res.t.on50)}</td>
                <td>{Math.abs(row.m.pre) < 0.005 ? '0' : fmt(row.m.pre, 2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {code}
    </div>
  );
}
