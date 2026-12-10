/**
 * What a high-pass and a low-pass filter do to an ERP. A simulated ERP (P1, N1, P2, P3) sits in a
 * long flat recording, is filtered as MNE would filter continuous data, and is compared with the
 * unfiltered waveform.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented, Slider, Checkbox, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { ERP_COMPONENTS, SFREQ, filterErp, maxAbsIn, peakIn, type FilterSpec } from './flShared';
import { erpCode } from './code/filtering';

const HP: (number | null)[] = [null, 0.01, 0.05, 0.1, 0.3, 0.5, 1, 2];
const LP: (number | null)[] = [null, 40, 30, 20, 10];
const T0 = -0.5;
const T1 = 1.5;

/** Readout value: three significant digits, and 0 below 0.005 µV. */
const v2 = (v: number) => (Math.abs(v) < 0.005 ? '0' : fmt(v, 2));

export default function FLErp() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [hpIdx, setHpIdx] = useState(6); // 1 Hz
  const [lpIdx, setLpIdx] = useState(0);
  const [design, setDesign] = useState<'fir' | 'iir'>('fir');
  const [phase, setPhase] = useState<'zero' | 'causal'>('zero');
  const [showDiff, setShowDiff] = useState(false);
  const hp = HP[hpIdx];
  const lp = LP[lpIdx];
  const spec: FilterSpec = useMemo(() => ({ lFreq: hp, hFreq: lp, design, phase, order: 4 }), [hp, lp, design, phase]);

  const res = useMemo(() => {
    if (!ready) return null;
    const r = filterErp(spec, ERP_COMPONENTS, T0, T1);
    const ms = r.t.map((v) => v * 1000);
    const m = (y: number[]) => ({
      p1: peakIn(ms, y, 60, 140, 1),
      n1: peakIn(ms, y, 120, 220, -1),
      p3: peakIn(ms, y, 300, 700, 1),
      pre: maxAbsIn(ms, y, -500, -1),
      late: peakIn(ms, y, 800, 1500, -1),
      dip: peakIn(ms, y.map((v, i) => v - r.truth[i]), 150, 400, -1),
    });
    return { ...r, ms, mt: m(r.truth), my: m(r.y), diff: r.y.map((v, i) => v - r.truth[i]) };
  }, [ready, spec]);

  const controls = (
    <div className="demo-controls">
      <Slider label="High-pass" value={hpIdx} min={0} max={HP.length - 1} format={(i) => (HP[i] == null ? 'none' : `${HP[i]} Hz`)} onChange={setHpIdx} />
      <Slider label="Low-pass" value={lpIdx} min={0} max={LP.length - 1} format={(i) => (LP[i] == null ? 'none' : `${LP[i]} Hz`)} onChange={setLpIdx} />
      <Segmented
        label="Design"
        value={design}
        onChange={setDesign}
        options={[
          { value: 'fir', label: 'FIR (MNE default)' },
          { value: 'iir', label: 'Butterworth, order 4' },
        ]}
      />
      <Segmented
        label="Phase"
        value={phase}
        onChange={setPhase}
        options={[
          { value: 'zero', label: 'Zero-phase' },
          { value: 'causal', label: 'Causal' },
        ]}
      />
      <Checkbox label="Show filtered − unfiltered" checked={showDiff} onChange={setShowDiff} />
    </div>
  );
  const code = <CodeBlock code={erpCode([spec], SFREQ)} />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );
  const { mt, my } = res;
  const pct = (a: number, b: number) => `${fmt((100 * a) / b, 2)}%`;
  const shift = (a: number, b: number) => {
    const d = a - b;
    return `${d > 0 ? '+' : ''}${Math.round(d)} ms`;
  };
  const series = [
    { y: res.truth, color: 'var(--text-muted)', dashed: true, label: 'unfiltered' },
    { y: res.y, color: 'var(--accent)', label: 'filtered' },
  ];
  if (showDiff) series.push({ y: res.diff, color: 'var(--c-pitfall)', label: 'difference' });
  return (
    <div>
      {controls}
      <LinePlot
        x={res.ms}
        xDomain={[T0 * 1000, T1 * 1000]}
        yDomain={[-6, 10]}
        height={280}
        xLabel="Time (ms)"
        yLabel="µV"
        vlines={[{ x: 0 }]}
        spans={[{ x0: 300, x1: 700, label: 'P3', color: 'var(--c-decide)' }]}
        series={series}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>unfiltered (simulated)</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>filtered</span>
        {showDiff && <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>filtered − unfiltered</span>}
      </div>
      <div className="demo-readout">
        <span>
          P3 <b>{v2(my.p3.amp)}</b> µV (<b>{pct(my.p3.amp, mt.p3.amp)}</b> of the true {v2(mt.p3.amp)} µV), peak moved by <b>{shift(my.p3.lat, mt.p3.lat)}</b>
        </span>
        <span>
          N1 <b>{v2(my.n1.amp)}</b> µV (true {v2(mt.n1.amp)}), P1 <b>{v2(my.p1.amp)}</b> µV (true {v2(mt.p1.amp)})
        </span>
        <span>
          largest change 150–400 ms <b>{v2(my.dip.amp)}</b> µV at {Math.round(my.dip.lat)} ms
        </span>
        <span>
          before 0 ms: <b>{v2(my.pre.v)}</b> µV
        </span>
        <span>
          most negative 800–1500 ms: <b>{v2(my.late.amp)}</b> µV
        </span>
      </div>
      {code}
    </div>
  );
}
