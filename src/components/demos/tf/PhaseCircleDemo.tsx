/**
 * Inter-trial phase coherence at one time-frequency point: N phases drawn from a von Mises
 * distribution, their mean vector, and how ITC's bias depends on the number of trials.
 */
import { useMemo, useState } from 'react';
import { itcBias, itcCritical, itcStats, vonMises } from '../../../lib/dsp/phase';
import { rng } from '../../../lib/dsp/random';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { phaseCircleCode } from './code/phaseInduced';

/** Modified Bessel functions I0 and I1 (power series). */
function bessel(x: number): [number, number] {
  let i0 = 0;
  let i1 = 0;
  let term = 1;
  for (let k = 0; k < 60; k++) {
    if (k > 0) term *= (x / 2) ** 2 / (k * k);
    i0 += term;
    i1 += (term * (x / 2)) / (k + 1);
  }
  return [i0, i1];
}
const population = (kappa: number) => (kappa < 1e-6 ? 0 : bessel(kappa)[1] / bessel(kappa)[0]);

const N_CURVE = Array.from({ length: 100 }, (_, i) => 3 + Math.round(((i / 99) ** 2) * 297));

export default function PhaseCircleDemo() {
  const [n, setN] = useState(20);
  const [kappa, setKappa] = useState(0);
  const [seed, setSeed] = useState(1);

  const phases = useMemo(() => {
    const rand = rng(1000 * seed + 7);
    return Array.from({ length: n }, () => vonMises(0.6, kappa, rand));
  }, [n, kappa, seed]);
  const st = itcStats(phases);
  const rho = population(kappa);

  const S = 260;
  const c = S / 2;
  const R = S / 2 - 22;
  return (
    <div>
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">Phase on each trial, and their mean vector</div>
          <svg className="demo-plot" viewBox={`0 0 ${S} ${S}`} role="img" aria-label="Phases on the unit circle" style={{ maxWidth: 300, margin: '0 auto', display: 'block' }}>
            <circle cx={c} cy={c} r={R} fill="none" stroke="var(--border)" />
            <line x1={c - R} x2={c + R} y1={c} y2={c} className="grid" />
            <line x1={c} x2={c} y1={c - R} y2={c + R} className="grid" />
            <circle cx={c} cy={c} r={R * itcBias(n)} fill="none" stroke="var(--text-muted)" strokeDasharray="3 3" />
            {phases.map((p, i) => (
              <circle key={i} cx={c + R * Math.cos(p)} cy={c - R * Math.sin(p)} r={4} fill="var(--accent)" fillOpacity={0.45} />
            ))}
            <line x1={c} y1={c} x2={c + R * st.itc * Math.cos(st.angle)} y2={c - R * st.itc * Math.sin(st.angle)} stroke="var(--c-pitfall)" strokeWidth={3} />
            <circle cx={c + R * st.itc * Math.cos(st.angle)} cy={c - R * st.itc * Math.sin(st.angle)} r={4} fill="var(--c-pitfall)" />
            <text x={c + R + 4} y={c - 4} className="tick">0°</text>
            <text x={c + 4} y={c - R - 6} className="tick">90°</text>
          </svg>
        </div>
        <div>
          <div className="demo-panel-title">ITC against the number of trials</div>
          <LinePlot
            x={N_CURVE}
            series={[
              { y: N_CURVE.map(itcBias), color: 'var(--text-muted)', dashed: true },
              { y: N_CURVE.map((k) => itcCritical(k)), color: 'var(--c-decide)', dashed: true },
              ...(kappa > 0 ? [{ y: N_CURVE.map(() => rho), color: 'var(--accent)' }] : []),
            ]}
            dots={[{ x: n, y: st.itc }]}
            yDomain={[0, 1]}
            xLabel="Trials"
            yLabel="ITC"
            height={260}
            width={420}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>expected ITC of random phases</span>
            <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>p &lt; 0.05 (Rayleigh test)</span>
            {kappa > 0 && <span style={{ ['--sw' as string]: 'var(--accent)' }}>true phase-locking</span>}
          </div>
        </div>
      </div>
      <div className="demo-controls">
        <Slider label="Trials" value={n} min={3} max={300} onChange={setN} />
        <Slider label="Phase concentration (von Mises κ)" value={kappa} min={0} max={4} step={0.1} format={(v) => v.toFixed(1)} onChange={setKappa} />
        <div style={{ alignSelf: 'end' }}>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>Draw new trials</button>
        </div>
      </div>
      <div className="demo-readout">
        <span>ITC <b>{st.itc.toFixed(3)}</b></span>
        <span>expected for random phases <b>{itcBias(n).toFixed(3)}</b></span>
        <span>PPC <b>{st.ppc.toFixed(3)}</b> (true ITC² = <b>{(rho * rho).toFixed(3)}</b>)</span>
        <span>Rayleigh Z <b>{fmt(st.z, 2)}</b>, p ≈ <b>{st.p < 0.001 ? '< 0.001' : st.p.toFixed(3)}</b></span>
      </div>
      <CodeBlock code={phaseCircleCode({ n, kappa })} title="Python: the same statistics, and how to get phases from EEG with MNE" />
    </div>
  );
}
