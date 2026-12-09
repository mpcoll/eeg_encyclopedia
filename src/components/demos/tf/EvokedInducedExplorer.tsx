/**
 * Total, evoked and induced power on simulated trials: an evoked 6 Hz response whose latency and
 * amplitude can vary from trial to trial, and an induced 40 Hz burst with a random phase.
 * All maps use the same reference: total power in the baseline, at each frequency.
 */
import { useEffect, useMemo, useState } from 'react';
import { average, baselineIndices } from '../../../lib/dsp/baseline';
import { morletKernel, tfrKernels } from '../../../lib/dsp/kernels';
import { frequencies } from '../../../lib/dsp/morlet';
import { gaussian, rng } from '../../../lib/dsp/random';
import { colouredNoise, timeVector } from '../../../lib/dsp/simulate';
import Heatmap, { type Rect } from '../Heatmap';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { evokedInducedCode } from './code/phaseInduced';

const SFREQ = 250;
const TIMES = timeVector(SFREQ, -0.8, 1.4);
const N = TIMES.length;
const MAX_TRIALS = 150;
const FREQS = frequencies(3, 60, 30, 'log');
const BANK = FREQS.map((f) => morletKernel(SFREQ, f, 6));
const BASELINE: [number, number] = [-0.5, -0.2];
const VIEW: [number, number] = [-0.5, 1.1];
const TRUTH: Rect[] = [
  { t0: 0.0, t1: 0.35, f0: 4, f1: 9, label: 'evoked' },
  { t0: 0.3, t1: 0.65, f0: 34, f1: 47, label: 'induced' },
];

const NOISE = (() => {
  const rand = rng(17);
  const randn = gaussian(rand);
  return Array.from({ length: MAX_TRIALS }, () => ({
    x: colouredNoise(N, 1, randn),
    z1: randn(),
    z2: randn(),
    phase: rand() * 2 * Math.PI,
    c: 0.47 + 0.04 * randn(),
  }));
})();

/** The evoked waveform: a damped 6 Hz deflection peaking around 0.15 s. */
const evokedAt = (t: number, lat: number) => {
  const d = t - 0.15 - lat;
  return 2 * Math.exp(-(d * d) / (2 * 0.07 ** 2)) * Math.cos(2 * Math.PI * 6 * d);
};

function regionDb(rows: Float64Array[], times: ArrayLike<number>, r: Rect): number {
  let s = 0;
  let n = 0;
  FREQS.forEach((f, k) => {
    if (f < r.f0 || f > r.f1) return;
    for (let i = 0; i < times.length; i++) if (times[i] >= r.t0 && times[i] <= r.t1) (s += rows[k][i]), n++;
  });
  return s / n;
}

export default function EvokedInducedExplorer() {
  const [nTrials, setNTrials] = useState(60);
  const [jitter, setJitter] = useState(0);
  const [ampVar, setAmpVar] = useState(0);
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);

  const res = useMemo(() => {
    if (!ready) return null;
    const trials = NOISE.slice(0, nTrials).map((nz) => {
      const lat = (jitter / 1000) * nz.z1;
      const gain = Math.max(0, 1 + (ampVar / 100) * nz.z2);
      return Float64Array.from(TIMES, (t, i) => {
        const g = 0.8 * Math.exp(-((t - nz.c) ** 2) / (2 * 0.1 ** 2)) * Math.cos(2 * Math.PI * 40 * t + nz.phase);
        return nz.x[i] + gain * evokedAt(t, lat) + g;
      });
    });
    const erp = average(trials);
    const total = tfrKernels(trials, BANK).power;
    const evoked = tfrKernels([erp], BANK).power;
    const residual = trials.map((x) => x.map((v, i) => v - erp[i]));
    const induced = tfrKernels(residual, BANK).power;
    const idx = baselineIndices(TIMES, BASELINE);
    const ref = total.map((r) => idx.reduce((s, i) => s + r[i], 0) / idx.length);
    const i0 = TIMES.findIndex((t) => t >= VIEW[0]);
    const i1 = TIMES.findIndex((t) => t > VIEW[1]);
    const db = (rows: Float64Array[]) => rows.map((r, k) => Float64Array.from(r.slice(i0, i1), (v) => 10 * Math.log10(v / ref[k])));
    const times = TIMES.slice(i0, i1);
    const maps = { total: db(total), evoked: db(evoked), induced: db(induced) };
    const floor = maps.evoked.reduce((s, r) => s + r.slice(0, Math.round(0.25 * SFREQ)).reduce((a, v) => a + v, 0), 0) / (FREQS.length * Math.round(0.25 * SFREQ));
    const band = (rows: Float64Array[]) => Array.from(times, (_, t) => {
      const ks = FREQS.map((f, k) => (f >= 4 && f <= 9 ? k : -1)).filter((k) => k >= 0);
      return 10 * Math.log10(ks.reduce((s, k) => s + 10 ** (rows[k][t] / 10), 0) / ks.length);
    });
    return {
      times,
      maps,
      floor,
      erp: Array.from(erp.slice(i0, i1)),
      bands: { total: band(maps.total), evoked: band(maps.evoked), induced: band(maps.induced) },
      cells: (['total', 'evoked', 'induced'] as const).map((k) => ({ k, ev: regionDb(maps[k], times, TRUTH[0]), ind: regionDb(maps[k], times, TRUTH[1]) })),
    };
  }, [nTrials, jitter, ampVar, ready]);

  if (!res) return <p className="demo-readout">Computing…</p>;
  const t = Array.from(res.times);
  const common = { times: res.times, freqs: FREQS, colormap: 'rdbu' as const, vmin: -8, vmax: 8, colorbarLabel: 'dB re. total baseline', markers: [{ t: 0 }], truth: TRUTH, height: 240, width: 420 };
  return (
    <div>
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">Total power: transform each trial, then average</div>
          <Heatmap data={res.maps.total} {...common} />
        </div>
        <div>
          <div className="demo-panel-title">Evoked power: transform the ERP</div>
          <Heatmap data={res.maps.evoked} {...common} />
        </div>
        <div>
          <div className="demo-panel-title">Induced power: subtract the ERP from each trial first</div>
          <Heatmap data={res.maps.induced} {...common} />
        </div>
        <div>
          <div className="demo-panel-title">4–9 Hz power in each map, and the ERP</div>
          <LinePlot
            x={t}
            series={[
              { y: res.bands.total, color: 'var(--text)' },
              { y: res.bands.evoked, color: 'var(--accent)' },
              { y: res.bands.induced, color: 'var(--c-pitfall)' },
              { y: res.erp.map((v) => -14 + 1.5 * v), color: 'var(--text-muted)' },
            ]}
            yDomain={[-20, 10]}
            xLabel="Time (s)"
            yLabel="dB re. total baseline"
            vlines={[{ x: 0 }]}
            height={240}
            width={420}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--text)' }}>total</span>
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>evoked</span>
            <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>induced</span>
            <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>ERP (scaled)</span>
          </div>
        </div>
      </div>
      <div className="demo-controls">
        <Slider label="Trials" value={nTrials} min={5} max={MAX_TRIALS} step={5} onChange={setNTrials} />
        <Slider label="Latency jitter of the evoked response (SD)" value={jitter} min={0} max={60} step={5} unit="ms" onChange={setJitter} />
        <Slider label="Amplitude variability of the evoked response (SD)" value={ampVar} min={0} max={100} step={10} unit="%" onChange={setAmpVar} />
      </div>
      <table className="demo-table">
        <thead>
          <tr><th>Mean inside box (dB)</th><th>Total</th><th>Evoked</th><th>Induced</th></tr>
        </thead>
        <tbody>
          <tr><td>Evoked 6 Hz response</td>{res.cells.map((c) => <td key={c.k}>{fmt(c.ev, 2)}</td>)}</tr>
          <tr><td>Induced 40 Hz burst</td>{res.cells.map((c) => <td key={c.k}>{fmt(c.ind, 2)}</td>)}</tr>
        </tbody>
      </table>
      <div className="demo-readout">
        <span>evoked map before the stimulus (its noise floor) <b>{fmt(res.floor, 2)} dB</b>, about −10·log₁₀(trials) = <b>{fmt(-10 * Math.log10(nTrials), 2)} dB</b></span>
      </div>
      <CodeBlock code={evokedInducedCode({ nTrials })} title="MNE-Python: the same analysis on your own data" note="The demo's trials are simulated; the code applies the same steps to an mne.Epochs object." />
    </div>
  );
}
