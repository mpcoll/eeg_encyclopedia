/**
 * Edge effects: near the epoch edges the wavelet extends beyond the data.
 * Compare zero-padding (MNE's default), mirror padding, and a longer epoch that is cropped afterwards.
 */
import { useDeferredValue, useMemo, useState } from 'react';
import { simulateTrials, type Burst } from '../../../lib/dsp/simulate';
import { edgeSamples, tfrMorlet } from '../../../lib/dsp/tfr';
import Heatmap from '../Heatmap';
import { LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { edgeCode } from './code/morlet';

const SFREQ = 200;
const BURST_T = 1.38;
const BURST_SD = 0.2 / (2 * Math.sqrt(2 * Math.LN2));
const BURSTS: Burst[] = [
  // A sustained 10 Hz rhythm (constant amplitude 1 throughout), plus a 22 Hz burst close to the end.
  { freq: 10, center: 0.5, fwhm: 1000, amplitude: 1, phaseLocked: true },
  { freq: 22, center: BURST_T, fwhm: 0.2, amplitude: 1, phaseLocked: true },
];
const FREQS = Array.from({ length: 27 }, (_, i) => 4 + i);
const EPOCH: [number, number] = [-0.5, 1.5];
const EXTRA = 1; // s added on each side for the "longer epoch" option

type Pad = 'zero' | 'reflect' | 'longer';

export default function EdgeDemo() {
  const [pad, setPad] = useState<Pad>('zero');
  const [n, setN] = useState(7);
  const dPad = useDeferredValue(pad);
  const dN = useDeferredValue(n);

  const res = useMemo(() => {
    const extra = dPad === 'longer' ? EXTRA : 0;
    const sim = simulateTrials({ sfreq: SFREQ, tmin: EPOCH[0] - extra, tmax: EPOCH[1] + extra, nTrials: 1, bursts: BURSTS, noise: 0.1, noiseExponent: 0, seed: 11 });
    const r = tfrMorlet(sim.trials, { sfreq: SFREQ, freqs: FREQS, nCycles: dN, norm: 'amplitude', pad: dPad === 'reflect' ? 'reflect' : 'zero' });
    const i0 = Math.round(extra * SFREQ);
    const nT = Math.round((EPOCH[1] - EPOCH[0]) * SFREQ) + 1;
    const amp = r.power.map((row) => Float64Array.from(row.slice(i0, i0 + nT), Math.sqrt));
    const times = Array.from(sim.times.slice(i0, i0 + nT));
    return { amp, times };
  }, [dPad, dN]);

  const edges = FREQS.map((f) => (pad === 'longer' ? 0 : edgeSamples(SFREQ, f, n) / SFREQ));
  const a10 = Array.from(res.amp[FREQS.indexOf(10)]);
  const a22 = Array.from(res.amp[FREQS.indexOf(22)]);

  return (
    <div>
      <Heatmap data={res.amp} times={res.times} freqs={FREQS} vmin={0} vmax={1.2} colorbarLabel="Amplitude" edgeSeconds={edges} height={260}
        truth={[{ t0: BURST_T - 0.1, t1: BURST_T + 0.1, f0: 21.5, f1: 22.5, label: '22 Hz' }]} />
      <div className="demo-controls" style={{ alignItems: 'end' }}>
        <Segmented<Pad>
          label="Beyond the epoch edges"
          value={pad}
          onChange={setPad}
          options={[
            { value: 'zero', label: 'Zeros (default)' },
            { value: 'reflect', label: 'Mirror' },
            { value: 'longer', label: 'Longer epoch, then crop' },
          ]}
        />
        <Slider label="Cycles" min={3} max={12} step={0.5} value={n} onChange={setN} />
      </div>
      <LinePlot
        title="Estimated amplitude (dashed: truth)"
        x={res.times}
        series={[
          { y: a10, label: '10 Hz' },
          { y: a22, label: '22 Hz', color: 'var(--c-pitfall)' },
          { y: res.times.map(() => 1), color: 'var(--text-muted)', dashed: true },
          { y: res.times.map((t) => Math.exp(-((t - BURST_T) ** 2) / (2 * BURST_SD ** 2))), color: 'var(--c-pitfall)', dashed: true },
        ]}
        yDomain={[0, 1.4]}
        xLabel="Time (s)"
        yLabel="Amplitude"
        height={220}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>10 Hz (sustained)</span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>22 Hz (burst at 1.38 s)</span>
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>dashed: true amplitudes</span>
      </div>
      <CodeBlock code={edgeCode(pad, n)} title="MNE-Python: the same analysis on your own data" note="The signal in this demo is simulated; the code applies the same padding choice to your own data." />
    </div>
  );
}
