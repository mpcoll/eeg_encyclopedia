/**
 * How line noise on the body becomes differential noise in the recording: the impedance-mismatch
 * potential divider, the amplifier's own CMRR and currents coupled into passive leads, with and
 * without a driven-right-leg (DRL) circuit. Illustrative component values.
 */
import { useMemo, useState } from 'react';
import { LinePlot, Segmented, Slider, Checkbox, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { interference } from '../../../lib/dsp/hardware';
import { LogLogPlot, Legend } from './hwPlots';
import { commonModeCode } from './code/hardware';

const BODY_CURRENT = 0.5e-6; // A, illustrative
const DRL_GAIN = 100; // illustrative loop gain
const LEAD_CURRENT = 0.5e-9; // A, illustrative, unshielded passive leads
const LINE_HZ = 60;

// slider positions are log10 of the value
const kOhm = (lg: number) => 10 ** lg * 1e3;

/** A fixed stretch of simulated background EEG (µV), 1 s at 1000 Hz: 1/f-like sum of sines plus alpha. */
const EEG = (() => {
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
  const n = 1000;
  const y = new Float64Array(n);
  const comps: [number, number, number][] = [];
  for (let f = 1; f <= 40; f++) comps.push([f, (f >= 8 && f <= 12 ? 9 : 6) / Math.sqrt(f), rnd() * 2 * Math.PI]);
  for (let i = 0; i < n; i++) {
    const t = i / 1000;
    let v = 0;
    for (const [f, a, ph] of comps) v += a * Math.sin(2 * Math.PI * f * t + ph);
    y[i] = v;
  }
  return y;
})();

export default function HWCommonMode() {
  const [lz1, setLz1] = useState(Math.log10(5));
  const [lz2, setLz2] = useState(Math.log10(50));
  const [lzin, setLzin] = useState(8); // 100 MΩ
  const [lzg, setLzg] = useState(Math.log10(20));
  const [cmrr, setCmrr] = useState(100);
  const [kind, setKind] = useState<'passive' | 'active'>('passive');
  const [drl, setDrl] = useState(false);

  const p = useMemo(() => {
    const zgnd = kOhm(lzg);
    const vcm = (BODY_CURRENT * zgnd) / (1 + (drl ? DRL_GAIN : 0));
    return { ze1: kOhm(lz1), ze2: kOhm(lz2), zin: 10 ** lzin, vcm, cmrrDb: cmrr, leadCurrent: kind === 'passive' ? LEAD_CURRENT : 0, zgnd };
  }, [lz1, lz2, lzin, lzg, cmrr, kind, drl]);
  const r = useMemo(() => interference(p), [p]);

  // sweep of the second electrode's impedance
  const sweep = useMemo(() => {
    const x: number[] = [];
    const div: number[] = [];
    const amp: number[] = [];
    const lead: number[] = [];
    const tot: number[] = [];
    for (let i = 0; i <= 120; i++) {
      const z2 = 1e3 * 10 ** ((i / 120) * Math.log10(500));
      const s = interference({ ...p, ze2: z2 });
      x.push(z2 / 1e3);
      div.push(s.divider * 1e6);
      amp.push(s.amplifier * 1e6);
      lead.push(s.leads * 1e6);
      tot.push(s.total * 1e6);
    }
    return { x, div, amp, lead, tot };
  }, [p]);

  const trace = useMemo(() => {
    const t: number[] = [];
    const y: number[] = [];
    const a = r.total * 1e6;
    for (let i = 0; i < 500; i++) {
      t.push(i);
      y.push(EEG[i] + a * Math.sin((2 * Math.PI * LINE_HZ * i) / 1000));
    }
    return { t, y };
  }, [r.total]);
  // Whole µV: the simulated trace can differ in its last digits between the server render and the browser.
  const yMax = Math.ceil(Math.max(40, ...trace.y.map(Math.abs)) * 1.05);

  return (
    <div>
      <div className="demo-row">
        <Slider label="Electrode 1 impedance" value={lz1} min={0} max={Math.log10(500)} step={0.01} onChange={setLz1} format={(v) => `${fmt(10 ** v, 1)} kΩ`} />
        <Slider label="Electrode 2 impedance" value={lz2} min={0} max={Math.log10(500)} step={0.01} onChange={setLz2} format={(v) => `${fmt(10 ** v, 1)} kΩ`} />
        <Slider label="Amplifier input impedance" value={lzin} min={6} max={10} step={0.05} onChange={setLzin} format={(v) => (10 ** v >= 1e9 ? `${fmt(10 ** (v - 9), 1)} GΩ` : `${fmt(10 ** (v - 6), 1)} MΩ`)} />
        <Slider label="Ground electrode impedance" value={lzg} min={0} max={Math.log10(200)} step={0.01} onChange={setLzg} format={(v) => `${fmt(10 ** v, 1)} kΩ`} />
        <Slider label="Amplifier CMRR" value={cmrr} min={60} max={120} step={1} onChange={setCmrr} format={(v) => `${v} dB`} />
      </div>
      <div className="demo-controls" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.6rem 1.2rem', alignItems: 'center', marginTop: '0.4rem' }}>
        <Segmented
          label="Electrodes"
          options={[
            { value: 'passive', label: 'Passive leads' },
            { value: 'active', label: 'Active (buffered)' },
          ]}
          value={kind}
          onChange={setKind}
        />
        <Checkbox label={`Driven right leg (loop gain ${DRL_GAIN})`} checked={drl} onChange={setDrl} />
      </div>
      <p className="demo-readout">
        <span>common-mode voltage <b>{fmt(p.vcm * 1e3, 2)} mV</b></span>
        <span style={{ color: 'var(--c-pitfall)' }}>mismatch <b>{fmt(r.divider * 1e6, 2)} µV</b></span>
        <span style={{ color: 'var(--c-decide)' }}>amplifier CMRR <b>{fmt(r.amplifier * 1e6, 2)} µV</b></span>
        <span style={{ color: 'var(--c-math)' }}>lead currents <b>{fmt(r.leads * 1e6, 2)} µV</b></span>
        <span>total 60 Hz <b>{fmt(r.total * 1e6, 2)} µV</b></span>
        <span>system CMRR <b>{fmt(r.systemCmrrDb, 2)} dB</b></span>
      </p>
      <div className="demo-row">
        <div>
          <p className="demo-sub">60 Hz in the recording as electrode 2’s impedance changes</p>
          <LogLogPlot
            x={sweep.x}
            series={[
              { y: sweep.div, color: 'var(--c-pitfall)' },
              { y: sweep.amp, color: 'var(--c-decide)', dashed: true },
              { y: sweep.lead, color: 'var(--c-math)' },
              { y: sweep.tot, color: 'var(--text)', width: 1.4, dashed: true },
            ]}
            xDomain={[1, 500]}
            yDomain={[1e-3, 1e3]}
            xLabel="electrode 2 impedance (kΩ)"
            yLabel="60 Hz amplitude (µV)"
            width={420}
            height={280}
            vlines={[{ x: p.ze1 / 1e3, label: 'equal' }]}
            dots={[{ x: p.ze2 / 1e3, y: Math.max(r.total * 1e6, 1e-3), color: 'var(--text)' }]}
          />
          <Legend
            items={[
              { label: 'mismatch', color: 'var(--c-pitfall)' },
              { label: 'amplifier CMRR', color: 'var(--c-decide)' },
              { label: 'lead currents', color: 'var(--c-math)' },
              { label: 'total', color: 'var(--text)' },
            ]}
          />
        </div>
        <div>
          <p className="demo-sub">What the channel looks like (0.5 s of simulated EEG plus that line noise)</p>
          <LinePlot
            x={trace.t}
            series={[{ y: trace.y, color: 'var(--accent)' }]}
            yDomain={[-yMax, yMax]}
            xLabel="time (ms)"
            yLabel="µV"
            width={420}
            height={280}
          />
        </div>
      </div>
      <CodeBlock
        title="The same budget with NumPy"
        code={commonModeCode({
          ze1: p.ze1,
          ze2: p.ze2,
          zin: p.zin,
          zgnd: p.zgnd,
          bodyCurrent: BODY_CURRENT,
          drlGain: drl ? DRL_GAIN : 0,
          cmrrDb: cmrr,
          leadCurrent: p.leadCurrent,
        })}
      />
    </div>
  );
}
