/**
 * Fixed vs IAF-anchored bands on two simulated spectra that differ only in their alpha frequency
 * (the argument of Klimesch, 1999), with an optional aperiodic 1/f background.
 */
import { useMemo, useState } from 'react';
import { Checkbox, LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { classicCode } from './code/bandsAlpha';

const DF = 0.25;
const FREQS = Array.from({ length: 157 }, (_, i) => 1 + i * DF); // 1 ... 40 Hz
const IAF_A = 10.5;

function spectrum(iaf: number, aperiodic: boolean): number[] {
  return FREQS.map((f) => 20 * Math.exp(-((f - iaf) ** 2) / (2 * 1.2 ** 2)) + (aperiodic ? 30 * f ** -1.2 : 0.5));
}

/** Band power over [f1, f2), or [f1, f2] with includeUpper (the COBIDAS beta band includes 30 Hz). */
function bandPower(p: number[], f1: number, f2: number, includeUpper = false): number {
  let s = 0;
  FREQS.forEach((f, i) => f >= f1 && (includeUpper ? f <= f2 : f < f2) && (s += p[i]));
  return s * DF;
}

type Scheme = 'fixed' | 'individual';

export default function BAClassicBands() {
  const [iafB, setIafB] = useState(8.5);
  const [aperiodic, setAperiodic] = useState(true);
  const [scheme, setScheme] = useState<Scheme>('fixed');

  const res = useMemo(() => {
    const who = [
      { name: 'A', iaf: IAF_A },
      { name: 'B', iaf: iafB },
    ].map(({ name, iaf }) => {
      const p = spectrum(iaf, aperiodic);
      const fixed = { theta: bandPower(p, 4, 8), alpha: bandPower(p, 8, 13) };
      const indiv = { theta: bandPower(p, iaf - 6, iaf - 4), alpha: bandPower(p, iaf - 4, iaf + 2) };
      return { name, iaf, p, fixed, indiv, thetaBeta: fixed.theta / bandPower(p, 13, 30, true) };
    });
    return who;
  }, [iafB, aperiodic]);

  const plot = (w: (typeof res)[number]) => {
    const spans =
      scheme === 'fixed'
        ? [
            { x0: 4, x1: 8, label: 'θ 4–8', color: 'var(--c-decide)' },
            { x0: 8, x1: 13, label: 'α 8–13', color: 'var(--accent)' },
          ]
        : [
            { x0: w.iaf - 6, x1: w.iaf - 4, label: 'θ', color: 'var(--c-decide)' },
            { x0: w.iaf - 4, x1: w.iaf + 2, label: 'α', color: 'var(--accent)' },
          ];
    return (
      <div>
        <div className="demo-panel-title">
          Participant {w.name}: IAF {fmt(w.iaf, 3)} Hz
        </div>
        <LinePlot
          x={FREQS}
          xDomain={[2, 30]}
          yDomain={[0, 24]}
          width={400}
          height={230}
          xLabel="Frequency (Hz)"
          yLabel="µV²/Hz"
          spans={spans}
          vlines={[{ x: w.iaf, color: 'var(--text-muted)' }]}
          series={[{ y: w.p, color: w.name === 'A' ? 'var(--text)' : 'var(--c-pitfall)' }]}
        />
      </div>
    );
  };

  const [A, B] = res;
  const cell = (v: number) => <td>{fmt(v, 2)}</td>;
  return (
    <div>
      <div className="demo-controls">
        <Slider label="IAF of participant B" value={iafB} min={8} max={12.5} step={0.25} unit="Hz" onChange={setIafB} />
        <Segmented<Scheme>
          label="Bands drawn"
          value={scheme}
          onChange={setScheme}
          options={[
            { value: 'fixed', label: 'Fixed' },
            { value: 'individual', label: 'Anchored to each IAF' },
          ]}
        />
        <Checkbox label="Aperiodic 1/f background" checked={aperiodic} onChange={setAperiodic} />
      </div>
      <div className="demo-pair">
        {plot(A)}
        {plot(B)}
      </div>
      <table className="demo-table">
        <thead>
          <tr>
            <th>Bands</th>
            <th>A: θ</th>
            <th>A: α</th>
            <th>A: θ/α</th>
            <th>B: θ</th>
            <th>B: α</th>
            <th>B: θ/α</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Fixed, COBIDAS (θ 4 to &lt;8, α 8 to &lt;13 Hz)</td>
            {cell(A.fixed.theta)}
            {cell(A.fixed.alpha)}
            {cell(A.fixed.theta / A.fixed.alpha)}
            {cell(B.fixed.theta)}
            {cell(B.fixed.alpha)}
            {cell(B.fixed.theta / B.fixed.alpha)}
          </tr>
          <tr>
            <td>Anchored (θ IAF−6 to −4, α IAF−4 to +2)</td>
            {cell(A.indiv.theta)}
            {cell(A.indiv.alpha)}
            {cell(A.indiv.theta / A.indiv.alpha)}
            {cell(B.indiv.theta)}
            {cell(B.indiv.alpha)}
            {cell(B.indiv.theta / B.indiv.alpha)}
          </tr>
        </tbody>
      </table>
      <p className="demo-note">Band power in µV² (density summed over the band). Neither simulated participant has any theta rhythm.</p>
      <div className="demo-readout">
        <span>
          fixed-band θ/β (COBIDAS: 4 to &lt;8 / 13 to 30 Hz): A <b>{fmt(A.thetaBeta, 2)}</b>, B <b>{fmt(B.thetaBeta, 2)}</b>
        </span>
      </div>
      <CodeBlock code={classicCode({ iafB, aperiodic })} title="Python code for the current settings" />
    </div>
  );
}
