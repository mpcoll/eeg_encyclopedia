/**
 * Simulated superposition of ERP components: the observed waveform is the sum of overlapping
 * components, so changing one component moves the peaks of its neighbours. Condition A is fixed;
 * condition B differs only in the components the reader changes.
 */
import { useEffect, useMemo, useState } from 'react';
import { Checkbox, LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { componentWave, peakIn, sumWaves, timeAxis, type Component } from './ecShared';
import { superpositionCode } from './code/erpComponents';

const T = timeAxis(-100, 800, 2);
const BASE: Component[] = [
  { name: 'N1', lat: 100, sd: 20, amp: -4 },
  { name: 'P2', lat: 180, sd: 30, amp: 4 },
  { name: 'N2', lat: 250, sd: 40, amp: -3 },
  { name: 'P3', lat: 340, sd: 100, amp: 5 },
];
const COMP_COLORS = ['var(--c-math)', 'var(--c-choose)', 'var(--c-decide)', 'var(--c-pitfall)'];
const P2_WIN: [number, number] = [150, 250];
const P3_WIN: [number, number] = [300, 600];

export default function ECSuperposition() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [dP3, setDP3] = useState(4);
  const [dN2, setDN2] = useState(0);
  const [shiftP3, setShiftP3] = useState(0);
  const [showComp, setShowComp] = useState(true);

  const compsB: Component[] = useMemo(
    () =>
      BASE.map((c) =>
        c.name === 'P3' ? { ...c, amp: c.amp + dP3, lat: c.lat + shiftP3 } : c.name === 'N2' ? { ...c, amp: c.amp - dN2 } : c,
      ),
    [dP3, dN2, shiftP3],
  );

  const res = useMemo(() => {
    const wa = BASE.map((c) => componentWave(c, T));
    const wb = compsB.map((c) => componentWave(c, T));
    const a = sumWaves(wa);
    const b = sumWaves(wb);
    return {
      a,
      b,
      wb,
      p2a: peakIn(T, a, ...P2_WIN, 1),
      p2b: peakIn(T, b, ...P2_WIN, 1),
      p3a: peakIn(T, a, ...P3_WIN, 1),
      p3b: peakIn(T, b, ...P3_WIN, 1),
    };
  }, [compsB]);

  const changed = [
    dN2 !== 0 ? `N2 ${dN2 > 0 ? 'larger' : 'smaller'} by ${Math.abs(dN2)} µV` : '',
    dP3 !== 0 ? `P3 ${dP3 > 0 ? 'larger' : 'smaller'} by ${Math.abs(dP3)} µV` : '',
    shiftP3 !== 0 ? `P3 ${shiftP3 > 0 ? 'later' : 'earlier'} by ${Math.abs(shiftP3)} ms` : '',
  ].filter(Boolean);

  const code = <CodeBlock code={superpositionCode(BASE, compsB)} title="MNE-Python equivalent of the current settings" />;
  const controls = (
    <div className="demo-controls">
      <Slider label="P3 in condition B: change in amplitude" value={dP3} min={-4} max={8} step={0.5} format={(v) => (v > 0 ? `+${v}` : `${v}`)} unit="µV" onChange={setDP3} />
      <Slider label="P3 in condition B: change in latency" value={shiftP3} min={-60} max={100} step={10} format={(v) => (v > 0 ? `+${v}` : `${v}`)} unit="ms" onChange={setShiftP3} />
      <Slider label="N2 in condition B: extra negativity" value={dN2} min={-2} max={4} step={0.5} format={(v) => (v > 0 ? `+${v}` : `${v}`)} unit="µV" onChange={setDN2} />
      <Checkbox label="Show the components of condition B" checked={showComp} onChange={setShowComp} />
    </div>
  );
  if (!ready)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const series = [
    ...(showComp ? res.wb.map((w, i) => ({ y: w, color: COMP_COLORS[i], dashed: true })) : []),
    { y: res.a, color: 'var(--text-muted)' },
    { y: res.b, color: 'var(--accent)' },
  ];
  const row = (label: string, pa: { lat: number; amp: number }, pb: { lat: number; amp: number }) => (
    <tr>
      <td>{label}</td>
      <td>
        {fmt(pa.lat, 3)} ms, {pa.amp.toFixed(1)} µV
      </td>
      <td>
        {fmt(pb.lat, 3)} ms, {pb.amp.toFixed(1)} µV
      </td>
    </tr>
  );
  return (
    <div>
      {controls}
      <LinePlot
        x={T}
        series={series}
        xLabel="Time (ms)"
        yLabel="Voltage (µV), positive up"
        yDomain={[-7, 13]}
        height={280}
        spans={[
          { x0: P2_WIN[0], x1: P2_WIN[1], label: 'P2 window', color: 'var(--c-choose)' },
          { x0: P3_WIN[0], x1: P3_WIN[1], label: 'P3 window', color: 'var(--c-pitfall)' },
        ]}
        dots={[
          { x: res.p2b.lat, y: res.p2b.amp, color: 'var(--accent)' },
          { x: res.p3b.lat, y: res.p3b.amp, color: 'var(--accent)' },
        ]}
      />
      <p className="demo-note">
        Grey: condition A (the sum of the four components at their default sizes). Blue: condition B.
        {showComp ? ' Dashed: the components of condition B (N1, P2, N2, P3), which add up to the blue line.' : ''} Dots: the
        largest positive value in each window, the way a peak measure would find it.
      </p>
      <table className="demo-table">
        <thead>
          <tr>
            <th>Peak in window</th>
            <th>Condition A</th>
            <th>Condition B</th>
          </tr>
        </thead>
        <tbody>
          {row('P2 (150–250 ms)', res.p2a, res.p2b)}
          {row('P3 (300–600 ms)', res.p3a, res.p3b)}
        </tbody>
      </table>
      <div className="demo-readout">
        <span>
          components that differ in B: <b>{changed.length ? changed.join('; ') : 'none'}</b>
        </span>
        <span>
          P2 component in B: <b>unchanged</b> (180 ms, 4 µV)
        </span>
      </div>
      <p className="demo-note">Simulated: Gaussian-shaped components chosen for illustration, not fitted to real data.</p>
      {code}
    </div>
  );
}
