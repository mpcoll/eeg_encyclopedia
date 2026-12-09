/**
 * Two ways to produce the same ERP (after the debate around Makeig et al., 2002): a partial reset
 * of the phase of ongoing 9–11 Hz activity, or an evoked response added to unchanged ongoing
 * activity. Both raise ITC; only the additive model raises power. NOT the original data.
 */
import { useEffect, useMemo, useState } from 'react';
import { average, baselineIndices } from '../../../lib/dsp/baseline';
import { morletKernel, tfrKernels } from '../../../lib/dsp/kernels';
import { gaussian, rng } from '../../../lib/dsp/random';
import { colouredNoise, timeVector } from '../../../lib/dsp/simulate';
import { LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { phaseResetCode } from './code/phaseInduced';

const SFREQ = 250;
const TIMES = timeVector(SFREQ, -1, 1.5);
const N = TIMES.length;
const N_TRIALS = 100;
const BANK = [morletKernel(SFREQ, 10, 5)];
const BASELINE: [number, number] = [-0.6, -0.2];
const VIEW: [number, number] = [-0.5, 1.0];
const RESET = 0.8; // fraction of each trial's phase that is reset
const TRANSITION = 0.1; // duration of the reset (s)

const smoothstep = (x: number) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));

const SIM = (() => {
  const rand = rng(23);
  const randn = gaussian(rand);
  const reset: Float64Array[] = [];
  const additive: Float64Array[] = [];
  const noise: Float64Array[] = [];
  // Each trial's phase moves from phi to (1 − RESET)·phi over TRANSITION seconds after 0 s.
  const prog = (t: number) => RESET * smoothstep(t / TRANSITION);
  // The additive model's evoked response is the expected average of the reset model's trials:
  // E[cos(2πft + c·phi)] over phi ~ U(−π, π) and f ~ U(9, 11) Hz, with c = 1 − prog(t).
  const sinc = (x: number) => (Math.abs(x) < 1e-9 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));
  const evoked = Float64Array.from(TIMES, (t) => Math.cos(2 * Math.PI * 10 * t) * sinc(2 * t) * sinc(1 - prog(t)));
  for (let k = 0; k < N_TRIALS; k++) {
    const f = 9 + 2 * rand();
    const phi = Math.PI * (2 * rand() - 1);
    reset.push(Float64Array.from(TIMES, (t) => Math.cos(2 * Math.PI * f * t + phi * (1 - prog(t)))));
    additive.push(Float64Array.from(TIMES, (t, i) => Math.cos(2 * Math.PI * f * t + phi) + evoked[i]));
    noise.push(colouredNoise(N, 1, randn));
  }
  return { reset, additive, noise };
})();

export default function ClassicPhaseReset() {
  const [noiseLevel, setNoiseLevel] = useState(0.6);
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);

  const res = useMemo(() => {
    if (!ready) return null;
    const idx = baselineIndices(TIMES, BASELINE);
    const i0 = TIMES.findIndex((t) => t >= VIEW[0]);
    const i1 = TIMES.findIndex((t) => t > VIEW[1]);
    const run = (signal: Float64Array[]) => {
      const trials = signal.map((x, k) => x.map((v, i) => v + noiseLevel * SIM.noise[k][i]));
      const { power, itc } = tfrKernels(trials, BANK, { itc: true });
      const p = power[0];
      const b = idx.reduce((s, i) => s + p[i], 0) / idx.length;
      return {
        erp: Array.from(average(trials).slice(i0, i1)),
        db: Array.from(p.slice(i0, i1), (v) => 10 * Math.log10(v / b)),
        itc: Array.from(itc![0].slice(i0, i1)),
      };
    };
    return { times: Array.from(TIMES.slice(i0, i1)), reset: run(SIM.reset), additive: run(SIM.additive) };
  }, [noiseLevel, ready]);

  if (!res) return <p className="demo-readout">Computing…</p>;
  const A = 'var(--accent)';
  const B = 'var(--c-pitfall)';
  const zero = res.times.map(() => 0);
  return (
    <div>
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">ERP (average of 100 trials)</div>
          <LinePlot x={res.times} series={[{ y: res.reset.erp, color: A }, { y: res.additive.erp, color: B, dashed: true }]} yDomain={[-1.2, 1.2]} xLabel="Time (s)" yLabel="Amplitude" vlines={[{ x: 0 }]} height={200} width={420} />
        </div>
        <div>
          <div className="demo-panel-title">Inter-trial phase coherence at 10 Hz</div>
          <LinePlot x={res.times} series={[{ y: res.reset.itc, color: A }, { y: res.additive.itc, color: B, dashed: true }]} yDomain={[0, 1]} xLabel="Time (s)" yLabel="ITC" vlines={[{ x: 0 }]} height={200} width={420} />
        </div>
      </div>
      <LinePlot
        title="Power at 10 Hz (dB re. baseline)"
        x={res.times}
        series={[{ y: res.reset.db, color: A }, { y: res.additive.db, color: B, dashed: true }, { y: zero, color: 'var(--text-muted)', dashed: true }]}
        yDomain={[-2, 4]}
        xLabel="Time (s)"
        yLabel="dB"
        vlines={[{ x: 0 }]}
        height={200}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: A }}>phase reset of ongoing 9–11 Hz activity</span>
        <span style={{ ['--sw' as string]: B }}>evoked response added to unchanged ongoing activity</span>
      </div>
      <Slider label="Background noise (pink)" value={noiseLevel} min={0} max={2} step={0.1} format={(v) => v.toFixed(1)} onChange={setNoiseLevel} />
      <CodeBlock code={phaseResetCode()} title="MNE-Python: the same analysis on your own data" note="The demo's trials are simulated; the code applies the same steps to an mne.Epochs object." />
    </div>
  );
}
