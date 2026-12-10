/**
 * compare-connectivity: how every phase or coherence measure depends on the number of epochs,
 * without coupling (pure bias) and with a fixed lagged coupling. Frequency-domain model of the
 * phase-synchrony page (src/components/demos/conn/connSim.ts): one Fourier coefficient per epoch.
 */
import { useMemo, useState } from 'react';
import { LinePlot, Segmented, seriesColors } from '../ui';
import CodeBlock from '../CodeBlock';
import { pairMeasures, simulatePair } from './connSim';
import type { ConnMethod } from '../../../lib/dsp/connectivity';
import { biasCode } from './code/compareConnectivity';

const NS = [5, 10, 20, 40, 80, 160, 320];
const REPS = 200;
type Scen = 'null' | 'coupled';
const SCEN: Record<Scen, { coupling: number; lagDeg: number }> = {
  null: { coupling: 0, lagDeg: 0 },
  coupled: { coupling: 0.3, lagDeg: 60 },
};
const METHODS: { id: ConnMethod; label: string; color: string; dash?: string }[] = [
  { id: 'coh', label: 'coherence', color: seriesColors[0] },
  { id: 'plv', label: 'PLV', color: seriesColors[0], dash: '5 4' },
  { id: 'imcoh', label: '|imaginary coherency|', color: seriesColors[1] },
  { id: 'pli', label: 'PLI', color: seriesColors[2] },
  { id: 'wpli', label: 'wPLI', color: seriesColors[2], dash: '5 4' },
  { id: 'ppc', label: 'PPC', color: seriesColors[3] },
  { id: 'wpli2_debiased', label: 'debiased wPLI²', color: seriesColors[4] },
];

export default function CCBias() {
  const [scen, setScen] = useState<Scen>('null');
  const curves = useMemo(() => {
    const ids = METHODS.map((m) => m.id);
    const out: Record<string, number[]> = {};
    for (const m of ids) out[m] = [];
    NS.forEach((n, ni) => {
      const sum: Record<string, number> = {};
      for (const m of ids) sum[m] = 0;
      for (let k = 0; k < REPS; k++) {
        const r = pairMeasures(simulatePair({ nEpochs: n, ...SCEN[scen], snr: Infinity, mix: 0, seed: 50000 + ni * 1000 + k }), ids);
        for (const m of ids) sum[m] += m === 'imcoh' ? Math.abs(r[m]) : r[m];
      }
      for (const m of ids) out[m].push(sum[m] / REPS);
    });
    return out;
  }, [scen]);

  const at = (m: ConnMethod, n: number) => curves[m][NS.indexOf(n)];
  return (
    <div>
      <div className="demo-controls">
        <Segmented<Scen>
          label="Signals"
          value={scen}
          options={[
            { value: 'null', label: 'Independent' },
            { value: 'coupled', label: 'Coupled (0.3, 60° lag)' },
          ]}
          onChange={setScen}
        />
      </div>
      <LinePlot
        x={NS}
        xLog
        series={METHODS.map((m) => ({ y: curves[m.id], color: m.color, label: m.label, dashed: !!m.dash }))}
        xLabel="Number of epochs (log scale)"
        yLabel="Mean value"
        yDomain={[-0.05, 1]}
      />
      <div className="demo-legend">
        {METHODS.map((m) => (
          <span key={m.id} style={{ ['--sw' as string]: m.color }}>
            {m.label}
            {m.dash ? ' (dashed)' : ''}
          </span>
        ))}
      </div>
      <div className="demo-readout">
        With 10 epochs: coherence <b>{at('coh', 10).toFixed(2)}</b>, PLI <b>{at('pli', 10).toFixed(2)}</b>, wPLI <b>{at('wpli', 10).toFixed(2)}</b>, PPC{' '}
        <b>{at('ppc', 10).toFixed(3)}</b>, debiased wPLI² <b>{at('wpli2_debiased', 10).toFixed(3)}</b>; with 320 epochs: coherence <b>{at('coh', 320).toFixed(2)}</b>, wPLI{' '}
        <b>{at('wpli', 320).toFixed(2)}</b>
      </div>
      <p className="demo-note">
        Mean over {REPS} simulations per point, one complex Fourier coefficient per epoch and signal, no noise or mixing.
        {scen === 'coupled' ? ' The coupled signals share 30% of their amplitude with a phase lag of 60°: the true coherence is 0.3; PPC estimates the square of the true PLV, and the debiased wPLI² the square of the true wPLI.' : ''}
      </p>
      <CodeBlock title="NumPy" code={biasCode({ scenario: scen })} />
    </div>
  );
}
