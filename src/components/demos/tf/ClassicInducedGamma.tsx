/**
 * Simulated illustration of the pattern reported by Tallon-Baudry et al. (1996):
 * an early phase-locked ("evoked") 40 Hz response in all conditions, and a later
 * non-phase-locked ("induced") ~40 Hz response around 280 ms, stronger for coherent triangles.
 * NOT the original data.
 */
import { useMemo, useState } from 'react';
import { applyBaseline, average } from '../../../lib/dsp/baseline';
import { simulateTrials, type Burst } from '../../../lib/dsp/simulate';
import { tfrMorlet } from '../../../lib/dsp/tfr';
import Heatmap from '../Heatmap';
import { LinePlot, Segmented } from '../ui';
import CodeBlock from '../CodeBlock';
import { inducedGammaCode } from './code/morlet';

const SFREQ = 250;
const FREQS = Array.from({ length: 21 }, (_, i) => 20 + 2 * i);
const BASELINE: [number, number] = [-0.3, -0.1];

type Condition = 'coherent' | 'none';
type View = 'total' | 'evoked';

function bursts(cond: Condition): Burst[] {
  return [
    // Slow phase-locked ERP deflections (outside the 20–60 Hz range shown in the map).
    { freq: 5, center: 0.17, fwhm: 0.18, amplitude: 2.5, phaseLocked: true },
    // Early evoked gamma: phase-locked, same in both conditions.
    { freq: 40, center: 0.1, fwhm: 0.06, amplitude: 0.9, phaseLocked: true, jitter: 0.001 },
    // Later induced gamma: random phase and latency jitter, stronger for coherent stimuli.
    { freq: 38, center: 0.28, fwhm: 0.12, amplitude: cond === 'coherent' ? 1.1 : 0.4, jitter: 0.03 },
  ];
}

const DATA = (['coherent', 'none'] as Condition[]).map((cond, k) =>
  simulateTrials({ sfreq: SFREQ, tmin: -0.5, tmax: 0.8, nTrials: 60, bursts: bursts(cond), noise: 1, noiseExponent: 0, seed: 20 + k }),
);

export default function ClassicInducedGamma() {
  const [cond, setCond] = useState<Condition>('coherent');
  const [view, setView] = useState<View>('total');

  const all = useMemo(
    () =>
      DATA.map((sim) => {
        const erp = average(sim.trials);
        const opts = { sfreq: SFREQ, freqs: FREQS, nCycles: 7, norm: 'amplitude' as const };
        const totalP = tfrMorlet(sim.trials, opts).power;
        const evokedP = tfrMorlet([erp], opts).power;
        // Both maps use the same reference: pre-stimulus *total* power at each frequency.
        const total = applyBaseline(totalP, sim.times, BASELINE, 'db');
        const ref = applyBaseline(totalP, sim.times, BASELINE, 'ratio').map((r, fi) => totalP[fi][0] / r[0]);
        const evoked = evokedP.map((row, fi) => Float64Array.from(row, (v) => 10 * Math.log10(v / ref[fi])));
        return { erp, total, evoked, times: sim.times };
      }),
    [],
  );

  const d = all[cond === 'coherent' ? 0 : 1];
  const crop = (rows: Float64Array[]) => rows.map((r) => r.slice(Math.round(0.2 * SFREQ), Math.round(1.1 * SFREQ) + 1));
  const times = d.times.slice(Math.round(0.2 * SFREQ), Math.round(1.1 * SFREQ) + 1);
  const map = crop(view === 'total' ? d.total : d.evoked);

  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0, marginBottom: '0.6rem' }}>
        <Segmented<Condition>
          label="Stimulus"
          value={cond}
          onChange={setCond}
          options={[
            { value: 'coherent', label: 'Coherent triangle' },
            { value: 'none', label: 'No triangle' },
          ]}
        />
        <Segmented<View>
          label="Analysis"
          value={view}
          onChange={setView}
          options={[
            { value: 'total', label: 'Wavelets on single trials' },
            { value: 'evoked', label: 'Wavelets on the ERP' },
          ]}
        />
      </div>
      <Heatmap
        data={map}
        times={times}
        freqs={FREQS}
        colormap="rdbu"
        vmin={-8}
        vmax={8}
        colorbarLabel="dB re. baseline total power"
        markers={[{ t: 0.1, label: '~100 ms' }, { t: 0.28, label: '~280 ms' }]}
        height={260}
      />
      <LinePlot
        title="ERP (average of 60 trials)"
        x={Array.from(times)}
        series={[{ y: Array.from(d.erp.slice(Math.round(0.2 * SFREQ), Math.round(1.1 * SFREQ) + 1)), color: 'var(--text)' }]}
        yDomain={[-3, 3]}
        xLabel="Time (s)"
        yLabel="Amplitude (a.u.)"
        vlines={[{ x: 0.1 }, { x: 0.28 }]}
        height={170}
      />
      <CodeBlock code={inducedGammaCode(cond, view)} title="MNE-Python: the same analysis on your own data" note="The trials in this demo are simulated. Replace the condition names and the channel with your own." />
    </div>
  );
}
