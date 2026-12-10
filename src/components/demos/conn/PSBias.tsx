/**
 * Sample-size bias: the mean of each measure over 200 simulated data sets, as a function of the
 * number of epochs, for independent signals or a fixed true coupling.
 */
import { useMemo, useState } from 'react';
import { LinePlot, Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import type { ConnMethod } from '../../../lib/dsp/connectivity';
import { BIAS_N, BIAS_REPS, BIAS_SCEN, measureDistribution, type BiasScenario } from './connSim';
import { biasCode } from './code/phaseSynchrony';

export const BIAS_METHODS: { m: ConnMethod; label: string; color: string; dashed?: boolean }[] = [
  { m: 'plv', label: 'PLV', color: 'var(--accent)' },
  { m: 'ppc', label: 'PPC (estimates PLV²)', color: 'var(--accent)', dashed: true },
  { m: 'pli', label: 'PLI', color: 'var(--c-decide)' },
  { m: 'pli2_unbiased', label: 'unbiased PLI²', color: 'var(--c-decide)', dashed: true },
  { m: 'wpli', label: 'wPLI', color: 'var(--c-pitfall)' },
  { m: 'wpli2_debiased', label: 'debiased wPLI²', color: 'var(--c-pitfall)', dashed: true },
];

export default function PSBias() {
  const [scen, setScen] = useState<BiasScenario>('null');
  const p = BIAS_SCEN[scen];
  const curves = useMemo(() => {
    const rows = BIAS_N.map((n) => measureDistribution({ ...p, nEpochs: n }, BIAS_METHODS.map((d) => d.m), BIAS_REPS, 100));
    return BIAS_METHODS.map((d) => rows.map((r) => r[d.m].mean));
  }, [scen]);
  const at = (n: number, k: number) => curves[k][BIAS_N.indexOf(n)];
  return (
    <div>
      <div className="demo-controls">
        <Segmented
          label="Signals"
          options={[
            { value: 'null', label: 'Independent' },
            { value: 'coupled', label: 'Weakly coupled, 60° lag' },
          ]}
          value={scen}
          onChange={setScen}
        />
      </div>
      <LinePlot
        x={BIAS_N}
        xLog
        series={BIAS_METHODS.map((d, i) => ({ y: curves[i], color: d.color, dashed: d.dashed, label: d.label }))}
        yDomain={[-0.05, 1]}
        xLabel="Number of epochs"
        yLabel={`Mean over ${BIAS_REPS} data sets`}
        height={280}
      />
      <div className="demo-legend">
        {BIAS_METHODS.map((d) => (
          <span key={d.m} style={{ ['--sw' as string]: d.color }}>
            {d.label}
            {d.dashed ? ' (dashed)' : ''}
          </span>
        ))}
      </div>
      <div className="demo-readout">
        {BIAS_METHODS.map((d, k) => (
          <span key={d.m}>
            {d.label}: <b>{at(10, k).toFixed(2)}</b> with 10 epochs, <b>{at(400, k).toFixed(2)}</b> with 400
          </span>
        ))}
      </div>
      <CodeBlock code={biasCode(scen)} title="Python: the same 200 data sets per epoch count" />
    </div>
  );
}
