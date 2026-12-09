/**
 * The number-of-cycles trade-off on simulated data with a known ground truth:
 * a brief 40 Hz burst (needs good temporal precision) and two close frequencies,
 * 20 and 26 Hz (need good spectral precision).
 */
import { useDeferredValue, useMemo, useState } from 'react';
import { fwhmFreq, fwhmTime, nCyclesFor, type CyclesSpec } from '../../../lib/dsp/morlet';
import { simulateTrials, type Burst } from '../../../lib/dsp/simulate';
import { edgeSamples, tfrMorlet } from '../../../lib/dsp/tfr';
import Heatmap from '../Heatmap';
import { Checkbox, LinePlot, fmt } from '../ui';
import CyclesControl, { defaultCycles } from './CyclesControl';
import CodeBlock from '../CodeBlock';
import { cyclesTradeoffCode } from './code/morlet';

const SFREQ = 200;
const BURSTS: Burst[] = [
  { freq: 40, center: 0.6, fwhm: 0.075, amplitude: 1.6 },
  { freq: 20, center: 1.9, fwhm: 0.9, amplitude: 0.7 },
  { freq: 26, center: 1.9, fwhm: 0.9, amplitude: 0.7 },
];
const SIM = simulateTrials({ sfreq: SFREQ, tmin: -0.5, tmax: 3, nTrials: 30, bursts: BURSTS, noise: 0.5, noiseExponent: 0, seed: 3 });
const FREQS = Array.from({ length: 58 }, (_, i) => 3 + i);
const SLICE_T = 1.9;
const SLICE_F = 40;
const truth = BURSTS.map((b) => ({ t0: b.center - b.fwhm / 2, t1: b.center + b.fwhm / 2, f0: b.freq - 0.5, f1: b.freq + 0.5, label: `${b.freq} Hz` }));

export default function CyclesTradeoff() {
  const [spec, setSpec] = useState<CyclesSpec>(defaultCycles.fixed);
  const [showTruth, setShowTruth] = useState(true);
  const [showEdges, setShowEdges] = useState(true);
  const deferred = useDeferredValue(spec);

  const res = useMemo(() => {
    const nCycles = nCyclesFor(deferred, FREQS);
    const r = tfrMorlet(SIM.trials, { sfreq: SFREQ, freqs: FREQS, nCycles, norm: 'amplitude' });
    return { ...r, edges: FREQS.map((f, i) => edgeSamples(SFREQ, f, nCycles[i]) / SFREQ) };
  }, [deferred]);

  const times = SIM.times;
  const tIdx = Math.round((SLICE_T - times[0]) * SFREQ);
  const fIdx = FREQS.indexOf(SLICE_F);
  const spectrum = res.power.map((row) => row[tIdx]);
  // Zoom on the 40 Hz burst so its apparent duration is easy to compare with the truth.
  const zoom = Array.from(times).map((t, i) => ({ t, i })).filter(({ t }) => t >= 0.1 && t <= 1.1);
  const zoomT = zoom.map(({ t }) => t);
  const timecourse = zoom.map(({ i }) => res.power[fIdx][i]);
  const nAt = (f: number) => nCyclesFor(spec, FREQS)[FREQS.indexOf(f)];

  return (
    <div style={{ opacity: deferred !== spec ? 0.7 : 1, transition: 'opacity 0.15s' }}>
      <Heatmap
        data={res.power}
        times={times}
        freqs={FREQS}
        colorbarLabel="Power (a.u.)"
        truth={showTruth ? truth : undefined}
        edgeSeconds={showEdges ? res.edges : undefined}
        markers={[{ t: SLICE_T, label: `${SLICE_T} s` }]}
        hlines={[{ f: SLICE_F, label: `${SLICE_F} Hz` }]}
        height={300}
      />
      <CyclesControl value={spec} onChange={setSpec} />
      <div style={{ marginTop: '0.4rem' }}>
        <Checkbox label="Show ground truth" checked={showTruth} onChange={setShowTruth} />
        <Checkbox label="Shade edge-affected zone (±3σt)" checked={showEdges} onChange={setShowEdges} />
      </div>
      <div className="demo-row" style={{ marginTop: '0.6rem' }}>
        <LinePlot
          title={`Spectrum at ${SLICE_T} s: are 20 and 26 Hz separated?`}
          x={FREQS}
          series={[{ y: spectrum }]}
          xLabel="Frequency (Hz)"
          vlines={[{ x: 20 }, { x: 26 }]}
          height={240}
          width={400}
        />
        <LinePlot
          title={`Power at ${SLICE_F} Hz: how long does the burst look?`}
          x={zoomT}
          series={[{ y: timecourse, color: 'var(--c-pitfall)' }]}
          xLabel="Time (s)"
          spans={[{ x0: truth[0].t0, x1: truth[0].t1, label: 'true', color: 'var(--c-pitfall)' }]}
          height={240}
          width={400}
        />
      </div>
      <table className="demo-table">
        <thead>
          <tr><th>Frequency</th><th>Cycles</th><th>Temporal FWHM</th><th>Spectral FWHM</th></tr>
        </thead>
        <tbody>
          {[6, 20, 40].map((f) => (
            <tr key={f}>
              <td>{f} Hz</td>
              <td>{fmt(nAt(f), 2)}</td>
              <td>{fmt(fwhmTime(f, nAt(f)) * 1000, 2)} ms</td>
              <td>{fmt(fwhmFreq(f, nAt(f)), 2)} Hz</td>
            </tr>
          ))}
        </tbody>
      </table>
      <CodeBlock code={cyclesTradeoffCode(spec)} title="MNE-Python: the same analysis on your own data" note="The trials in this demo are simulated; the code applies the same analysis to your own epochs." />
    </div>
  );
}
