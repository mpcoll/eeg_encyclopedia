/**
 * Compare filter designs on the same simulated ERP: high-pass cutoffs and designs, or low-pass
 * cutoffs and designs, with what each does to amplitudes, latencies and the baseline.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented, fmt, seriesColors } from '../ui';
import CodeBlock from '../CodeBlock';
import { ERP_COMPONENTS, SFREQ, filterErp, maxAbsIn, peakIn, specLabel, type FilterSpec } from './flShared';
import { erpCode } from './code/filtering';

type Mode = 'hp' | 'lp';
const T0 = -0.5;
const T1 = 1.5;

const HP_SET: FilterSpec[] = [
  { lFreq: 0.01, hFreq: null, design: 'fir', phase: 'zero' },
  { lFreq: 0.1, hFreq: null, design: 'fir', phase: 'zero' },
  { lFreq: 0.1, hFreq: null, design: 'iir', phase: 'zero', order: 2 },
  { lFreq: 0.5, hFreq: null, design: 'fir', phase: 'zero' },
  { lFreq: 1, hFreq: null, design: 'fir', phase: 'zero' },
  { lFreq: 1, hFreq: null, design: 'iir', phase: 'zero', order: 4 },
  { lFreq: 1, hFreq: null, design: 'fir', phase: 'causal' },
  { lFreq: 1, hFreq: null, design: 'iir', phase: 'causal', order: 4 },
];
const LP_SET: FilterSpec[] = [
  { lFreq: null, hFreq: 40, design: 'fir', phase: 'zero' },
  { lFreq: null, hFreq: 30, design: 'fir', phase: 'zero' },
  { lFreq: null, hFreq: 20, design: 'fir', phase: 'zero' },
  { lFreq: null, hFreq: 10, design: 'fir', phase: 'zero' },
  { lFreq: null, hFreq: 30, design: 'iir', phase: 'zero', order: 4 },
  { lFreq: null, hFreq: 30, design: 'fir', phase: 'causal' },
  { lFreq: null, hFreq: 30, design: 'iir', phase: 'causal', order: 4 },
];
const DEFAULT_ON: Record<Mode, number[]> = { hp: [1, 4, 6], lp: [1, 3, 5] };

/** First time (ms) after `from` at which y reaches `frac` of the peak value `peak` (same sign). */
function onset(ms: number[], y: number[], from: number, to: number, peak: number, frac: number) {
  for (let i = 0; i < ms.length; i++) if (ms[i] >= from && ms[i] <= to && Math.sign(peak) * y[i] >= frac * Math.abs(peak)) return ms[i];
  return NaN;
}

export default function CFArena() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [mode, setMode] = useState<Mode>('hp');
  const [on, setOn] = useState<Record<Mode, number[]>>(DEFAULT_ON);
  const set = mode === 'hp' ? HP_SET : LP_SET;

  const res = useMemo(() => {
    if (!ready) return null;
    const rows = set.map((s) => {
      const r = filterErp(s, ERP_COMPONENTS, T0, T1);
      const ms = r.t.map((v) => v * 1000);
      const n1 = peakIn(ms, r.y, 120, 220, -1);
      const p1 = peakIn(ms, r.y, 60, 140, 1);
      const p3 = peakIn(ms, r.y, 300, 700, 1);
      return {
        s,
        ms,
        y: r.y,
        truth: r.truth,
        p1,
        n1,
        p3,
        p1on: onset(ms, r.y, 0, 140, p1.amp, 0.5),
        pre: maxAbsIn(ms, r.y, -500, -1),
        late: peakIn(ms, r.y, 800, 1500, -1),
        dip: peakIn(ms, r.y.map((v, i) => v - r.truth[i]), 150, 400, -1),
        len: r.built.h ? r.built.h.length / SFREQ : NaN,
      };
    });
    const t = rows[0];
    const truth = {
      p1: peakIn(t.ms, t.truth, 60, 140, 1),
      n1: peakIn(t.ms, t.truth, 120, 220, -1),
      p3: peakIn(t.ms, t.truth, 300, 700, 1),
    };
    return { rows, truth, p1on: onset(t.ms, t.truth, 0, 140, truth.p1.amp, 0.5) };
  }, [ready, set]);

  const toggle = (i: number) =>
    setOn((o) => ({ ...o, [mode]: o[mode].includes(i) ? o[mode].filter((j) => j !== i) : [...o[mode], i].slice(-4) }));
  const controls = (
    <div className="demo-controls">
      <Segmented
        label="Compare"
        value={mode}
        onChange={setMode}
        options={[
          { value: 'hp', label: 'High-pass filters' },
          { value: 'lp', label: 'Low-pass filters' },
        ]}
      />
    </div>
  );
  const shown = on[mode].filter((i) => i < set.length);
  const code = <CodeBlock code={erpCode(shown.map((i) => set[i]), SFREQ)} note="The designs ticked in the table, each applied to a fresh copy of the recording." />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );
  const { rows, truth } = res;
  const sh = (a: number, b: number) => {
    const d = Math.round(a - b);
    return `${d > 0 ? '+' : ''}${d}`;
  };
  // values below 0.005 µV (e.g. the tails of the Gaussian components before 0 ms) are shown as 0
  const small = (v: number) => (Math.abs(v) < 0.005 ? '0' : fmt(v, 2));
  const colorOf = (i: number) => seriesColors[(shown.indexOf(i) + 1) % seriesColors.length];
  const xd: [number, number] = mode === 'hp' ? [T0 * 1000, T1 * 1000] : [-100, 400];
  return (
    <div>
      {controls}
      <LinePlot
        x={rows[0].ms}
        xDomain={xd}
        yDomain={mode === 'hp' ? [-6, 10] : [-5, 9]}
        height={270}
        xLabel="Time (ms)"
        yLabel="µV"
        vlines={[{ x: 0 }]}
        series={[{ y: rows[0].truth, color: 'var(--text-muted)', dashed: true }, ...shown.map((i) => ({ y: rows[i].y, color: colorOf(i) }))]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>unfiltered (simulated)</span>
        {shown.map((i) => (
          <span key={i} style={{ ['--sw' as string]: colorOf(i) }}>
            {specLabel(set[i])}
          </span>
        ))}
      </div>
      <p className="demo-note">Tick up to four designs in the table to plot them.</p>
      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            {mode === 'hp' ? (
              <tr>
                <th></th>
                <th>Design</th>
                <th>P3 (µV)</th>
                <th>P3 peak (ms)</th>
                <th>150–400 ms change (µV)</th>
                <th>Before 0 ms (µV)</th>
                <th>800–1500 ms (µV)</th>
                <th>FIR length (s)</th>
              </tr>
            ) : (
              <tr>
                <th></th>
                <th>Design</th>
                <th>P1 (µV)</th>
                <th>P1 50% onset (ms)</th>
                <th>N1 (µV)</th>
                <th>N1 peak (ms)</th>
                <th>Before 0 ms (µV)</th>
                <th>FIR length (s)</th>
              </tr>
            )}
          </thead>
          <tbody>
            <tr>
              <td></td>
              <td>No filter</td>
              {mode === 'hp' ? (
                <>
                  <td>{fmt(truth.p3.amp, 2)}</td>
                  <td>{Math.round(truth.p3.lat)}</td>
                  <td>0</td>
                  <td>0</td>
                  <td>0</td>
                  <td>–</td>
                </>
              ) : (
                <>
                  <td>{fmt(truth.p1.amp, 2)}</td>
                  <td>{Math.round(res.p1on)}</td>
                  <td>{fmt(truth.n1.amp, 2)}</td>
                  <td>{Math.round(truth.n1.lat)}</td>
                  <td>0</td>
                  <td>–</td>
                </>
              )}
            </tr>
            {rows.map((r, i) => (
              <tr key={i}>
                <td>
                  <input type="checkbox" aria-label={`plot ${specLabel(r.s)}`} checked={shown.includes(i)} onChange={() => toggle(i)} />
                </td>
                <td>{specLabel(r.s)}</td>
                {mode === 'hp' ? (
                  <>
                    <td>
                      {fmt(r.p3.amp, 2)} ({fmt((100 * r.p3.amp) / truth.p3.amp, 2)}%)
                    </td>
                    <td>
                      {Math.round(r.p3.lat)} ({sh(r.p3.lat, truth.p3.lat)})
                    </td>
                    <td>{fmt(r.dip.amp, 2)}</td>
                    <td>{small(r.pre.v)}</td>
                    <td>{fmt(r.late.amp, 2)}</td>
                    <td>{Number.isFinite(r.len) ? fmt(r.len, 3) : 'IIR'}</td>
                  </>
                ) : (
                  <>
                    <td>{fmt(r.p1.amp, 2)}</td>
                    <td>
                      {Math.round(r.p1on)} ({sh(r.p1on, res.p1on)})
                    </td>
                    <td>{fmt(r.n1.amp, 2)}</td>
                    <td>
                      {Math.round(r.n1.lat)} ({sh(r.n1.lat, truth.n1.lat)})
                    </td>
                    <td>{small(r.pre.v)}</td>
                    <td>{Number.isFinite(r.len) ? fmt(r.len, 3) : 'IIR'}</td>
                  </>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {code}
    </div>
  );
}
