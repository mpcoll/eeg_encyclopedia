/**
 * Envelope correlation and volume conduction (simulated): two alpha-band sources, linearly mixed
 * into two sensors; plain vs orthogonalized amplitude-envelope correlation as the mixing grows.
 */
import { useMemo, useState } from 'react';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import {
  AE_SFREQ,
  analyticComponents,
  mixSensors,
  pairMeasures,
  shiftNull,
  simulateSources,
  type AECoupling,
} from './aeSim';
import { aecMatrix } from '../../../lib/dsp/envelope';
import { aeLeakageCode } from './code/envelopeCorrelation';

const MIX = Array.from({ length: 19 }, (_, i) => i * 0.05);
const COUPLINGS: { value: AECoupling; label: string }[] = [
  { value: 'none', label: 'None' },
  { value: 'envelope', label: 'Shared envelopes' },
  { value: 'zerolag', label: 'Zero-lag copy' },
  { value: 'lagged', label: 'Lagged copy (25 ms)' },
];

export default function AELeakage() {
  const [coupling, setCoupling] = useState<AECoupling>('none');
  const [rho, setRho] = useState(0.6);
  const [mix, setMix] = useState(0.3);
  const [duration, setDuration] = useState(120);
  const [seed, setSeed] = useState(1);

  const comp = useMemo(() => analyticComponents(simulateSources(duration, coupling, coupling === 'none' ? 0 : rho, seed)), [duration, coupling, rho, seed]);
  const truth = useMemo(() => ({ plain: aecMatrix([comp.s1, comp.s2])[1], orth: aecMatrix([comp.s1, comp.s2], { orthogonalize: 'pairwise' })[1] }), [comp]);
  const sweep = useMemo(() => MIX.map((m) => {
    const { a, b } = mixSensors(comp, m);
    return pairMeasures(a, b);
  }), [comp]);
  const sensors = useMemo(() => mixSensors(comp, mix), [comp, mix]);
  const now = useMemo(() => pairMeasures(sensors.a, sensors.b), [sensors]);
  const nul = useMemo(() => shiftNull(sensors.a, sensors.b), [sensors]);

  const nShow = 10 * AE_SFREQ;
  const t = Array.from({ length: nShow }, (_, i) => i / AE_SFREQ);
  const pick = (x: Float64Array) => Array.from(x.subarray(0, nShow));
  const env = (s: { re: Float64Array; im: Float64Array }) => Array.from({ length: nShow }, (_, i) => Math.hypot(s.re[i], s.im[i]));
  const lim = Math.max(...env(sensors.a), ...env(sensors.b)) * 1.05;

  return (
    <div>
      <div className="demo-row">
        <div>
          <div className="demo-panel-title">Two sensors, 8–13 Hz, first 10 s (oscillating line: signal; smooth line: envelope)</div>
          <LinePlot
            x={t}
            series={[
              { y: pick(sensors.a.re), color: 'var(--accent)' },
              { y: env(sensors.a), color: 'var(--accent)' },
            ]}
            yDomain={[-lim, lim]}
            height={120}
            width={420}
            yLabel="sensor A"
          />
          <LinePlot
            x={t}
            series={[
              { y: pick(sensors.b.re), color: 'var(--c-pitfall)' },
              { y: env(sensors.b), color: 'var(--c-pitfall)' },
            ]}
            yDomain={[-lim, lim]}
            height={140}
            width={420}
            xLabel="Time (s)"
            yLabel="sensor B"
          />
        </div>
        <div>
          <div className="demo-panel-title">Envelope correlation between the sensors, against mixing</div>
          <LinePlot
            x={MIX}
            series={[
              { y: sweep.map((s) => s.plain), color: 'var(--accent)' },
              { y: sweep.map((s) => s.orth), color: 'var(--c-decide)' },
              { y: MIX.map(() => truth.plain), color: 'var(--accent)', dashed: true },
              { y: MIX.map(() => nul.plain), color: 'var(--text-muted)', dashed: true },
            ]}
            dots={[
              { x: mix, y: now.plain, color: 'var(--accent)' },
              { x: mix, y: now.orth, color: 'var(--c-decide)' },
            ]}
            yDomain={[-0.1, 1]}
            xLabel="Mixing (fraction of each source in the other sensor)"
            yLabel="AEC"
            height={270}
            width={420}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>plain AEC</span>
            <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>orthogonalized AEC</span>
            <span style={{ ['--sw' as string]: 'var(--accent)', opacity: 0.7 }}>dashed: plain AEC of the sources themselves</span>
            <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>chance (95%, shifted surrogates)</span>
          </div>
        </div>
      </div>
      <div className="demo-controls">
        <Segmented label="True coupling between the sources" options={COUPLINGS} value={coupling} onChange={setCoupling} />
        <Slider label="Coupling strength ρ" value={rho} min={0} max={1} step={0.05} format={(v) => v.toFixed(2)} onChange={setRho} />
        <Slider label="Mixing" value={mix} min={0} max={0.9} step={0.05} format={(v) => v.toFixed(2)} onChange={setMix} />
        <Slider label="Recording length" value={duration} min={30} max={300} step={30} unit="s" onChange={setDuration} />
        <div style={{ alignSelf: 'end' }}>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>New simulation</button>
        </div>
      </div>
      <div className="demo-readout">
        <span>plain AEC <b>{fmt(now.plain, 2)}</b></span>
        <span>orthogonalized <b>{fmt(now.orth, 2)}</b></span>
        <span>chance (95%): plain <b>{fmt(nul.plain, 2)}</b>, orthogonalized <b>{fmt(nul.orth, 2)}</b></span>
        <span>sources themselves: plain <b>{fmt(truth.plain, 2)}</b>, orthogonalized <b>{fmt(truth.orth, 2)}</b></span>
        <span>|coherency| <b>{fmt(now.coh, 2)}</b>, |imaginary| <b>{fmt(now.icoh, 2)}</b></span>
      </div>
      <CodeBlock
        code={aeLeakageCode({ coupling, rho: coupling === 'none' ? 0 : rho, mix, duration, seed })}
        title="Python: the same simulation (the browser’s random numbers), filtered with MNE and scored with mne-connectivity"
      />
    </div>
  );
}
