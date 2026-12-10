/**
 * Phase-synchrony measures as a function of the phase lag between two simulated signals, with
 * noise, zero-lag leakage and the number of epochs.
 */
import { useMemo, useState } from 'react';
import { LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import type { ConnMethod } from '../../../lib/dsp/connectivity';
import { pairMeasures, simulatePair } from './connSim';
import { lagCode } from './code/phaseSynchrony';

export const LAG_METHODS: { m: ConnMethod; label: string; color: string; dashed?: boolean }[] = [
  { m: 'plv', label: 'PLV', color: 'var(--accent)' },
  { m: 'ppc', label: 'PPC', color: 'var(--accent)', dashed: true },
  { m: 'imcoh', label: '|imag. coherency|', color: 'var(--c-math)' },
  { m: 'pli', label: 'PLI', color: 'var(--c-decide)' },
  { m: 'wpli', label: 'wPLI', color: 'var(--c-pitfall)' },
  { m: 'wpli2_debiased', label: 'debiased wPLI²', color: 'var(--c-pitfall)', dashed: true },
];
const LAGS = Array.from({ length: 37 }, (_, i) => i * 5);

export default function PSLag() {
  const [coupling, setCoupling] = useState(0.5);
  const [snrDb, setSnrDb] = useState(5);
  const [mix, setMix] = useState(0);
  const [nEpochs, setNEpochs] = useState(100);
  const [lag, setLag] = useState(30);
  const snr = 10 ** (snrDb / 10);
  const methods = LAG_METHODS.map((d) => d.m);
  const curves = useMemo(() => {
    const rows = LAGS.map((l) => pairMeasures(simulatePair({ nEpochs, coupling, lagDeg: l, snr, mix, seed: 1 }), methods));
    return LAG_METHODS.map((d) => rows.map((r) => (d.m === 'imcoh' ? Math.abs(r[d.m]) : r[d.m])));
  }, [coupling, snr, mix, nEpochs]);
  const now = useMemo(() => pairMeasures(simulatePair({ nEpochs, coupling, lagDeg: lag, snr, mix, seed: 1 }), methods), [coupling, snr, mix, nEpochs, lag]);
  return (
    <div>
      <LinePlot
        x={LAGS}
        series={LAG_METHODS.map((d, i) => ({ y: curves[i], color: d.color, dashed: d.dashed, label: d.label }))}
        dots={LAG_METHODS.map((d) => ({ x: lag, y: d.m === 'imcoh' ? Math.abs(now[d.m]) : now[d.m], color: d.color }))}
        vlines={[{ x: lag }]}
        xDomain={[0, 180]}
        yDomain={[-0.1, 1]}
        xLabel="Phase lag of y behind x (degrees)"
        yLabel="Value"
        height={280}
      />
      <div className="demo-legend">
        {LAG_METHODS.map((d) => (
          <span key={d.m} style={{ ['--sw' as string]: d.color }}>
            {d.label}
            {d.dashed ? ' (dashed)' : ''}
          </span>
        ))}
      </div>
      <div className="demo-controls">
        <Slider label="Phase lag" value={lag} min={0} max={180} step={5} format={(v) => `${v}°`} onChange={setLag} />
        <Slider label="Coupling" value={coupling} min={0} max={1} step={0.05} format={(v) => v.toFixed(2)} onChange={setCoupling} />
        <Slider label="Signal-to-noise ratio" value={snrDb} min={-10} max={20} step={1} format={(v) => `${v} dB`} onChange={setSnrDb} />
        <Slider label="Zero-lag leakage of x into y" value={mix} min={0} max={0.8} step={0.05} format={(v) => v.toFixed(2)} onChange={setMix} />
        <Slider label="Epochs" value={nEpochs} min={10} max={400} step={10} onChange={setNEpochs} />
      </div>
      <div className="demo-readout">
        {LAG_METHODS.map((d) => (
          <span key={d.m}>
            {d.label} <b>{(d.m === 'imcoh' ? Math.abs(now[d.m]) : now[d.m]).toFixed(2)}</b>
          </span>
        ))}
      </div>
      <CodeBlock code={lagCode({ nEpochs, coupling, lag, snrDb, mix })} title="Python: the same epochs and measures (mne-connectivity's formulas)" />
    </div>
  );
}
