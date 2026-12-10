/**
 * Ongoing, evoked and induced activity mixed in the same simulated trials: what one trial shows,
 * what survives averaging (the ERP), and power computed before vs after averaging at the
 * frequency of each kind of activity.
 */
import { useEffect, useMemo, useState } from 'react';
import { average, baselineIndices } from '../../../lib/dsp/baseline';
import { morletKernel, tfrKernels } from '../../../lib/dsp/kernels';
import { gaussian, rng } from '../../../lib/dsp/random';
import { bandNoise, colouredNoise, timeVector } from '../../../lib/dsp/simulate';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { threeKindsCode } from './code/evokedInducedOngoing';

const SFREQ = 250;
const TIMES = timeVector(SFREQ, -0.8, 1.2);
const N = TIMES.length;
const MAX_TRIALS = 200;
const BASELINE: [number, number] = [-0.5, -0.2];
const VIEW: [number, number] = [-0.5, 1.0];

type Band = '5' | '10' | '40';
const BANDS: Record<Band, { f: number; cycles: number; win: [number, number]; kind: string; short: string }> = {
  '5': { f: 5, cycles: 3, win: [0.05, 0.35], kind: 'evoked response', short: 'evoked' },
  '10': { f: 10, cycles: 5, win: [0.5, 0.9], kind: 'ongoing alpha', short: 'ongoing' },
  '40': { f: 40, cycles: 7, win: [0.3, 0.5], kind: 'induced burst', short: 'induced' },
};
const KEYS = Object.keys(BANDS) as Band[];
const BANK = KEYS.map((k) => morletKernel(SFREQ, BANDS[k].f, BANDS[k].cycles));

const g = (t: number, c: number, sd: number) => Math.exp(-((t - c) ** 2) / (2 * sd * sd));
/** The evoked waveform: P1, N1 and P2-like deflections, identical on every trial. */
const EVOKED = Float64Array.from(TIMES, (t) => 1.5 * g(t, 0.1, 0.02) - 2.5 * g(t, 0.17, 0.03) + 2 * g(t, 0.27, 0.05));

const SIM = (() => {
  const rand = rng(41);
  const randn = gaussian(rand);
  return Array.from({ length: MAX_TRIALS }, () => {
    const pink = colouredNoise(N, 1, randn);
    const alpha = bandNoise(N, SFREQ, 8, 12, randn);
    const phase = rand() * 2 * Math.PI;
    const ongoing = Float64Array.from(pink, (v, i) => v + alpha[i]);
    const induced = Float64Array.from(TIMES, (t) => 1.2 * g(t, 0.4, 0.08) * Math.cos(2 * Math.PI * 40 * t + phase));
    return { ongoing, induced };
  });
})();

export default function ThreeKindsDemo() {
  const [ongoing, setOngoing] = useState(1);
  const [evokedAmp, setEvokedAmp] = useState(1);
  const [inducedAmp, setInducedAmp] = useState(1);
  const [nTrials, setNTrials] = useState(50);
  const [band, setBand] = useState<Band>('40');
  const [trial, setTrial] = useState(0);
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);

  const res = useMemo(() => {
    if (!ready) return null;
    const trials = SIM.slice(0, nTrials).map((s) =>
      Float64Array.from(TIMES, (_, i) => ongoing * s.ongoing[i] + evokedAmp * EVOKED[i] + inducedAmp * s.induced[i]),
    );
    const erp = average(trials);
    const total = tfrKernels(trials, BANK).power;
    const evoked = tfrKernels([erp], BANK).power;
    const idx = baselineIndices(TIMES, BASELINE);
    const i0 = TIMES.findIndex((t) => t >= VIEW[0]);
    const i1 = TIMES.findIndex((t) => t > VIEW[1]);
    const perBand = KEYS.map((k, b) => {
      const ref = idx.reduce((s, i) => s + total[b][i], 0) / idx.length;
      const db = (p: Float64Array) => Array.from(p, (v) => 10 * Math.log10(Math.max(v, 1e-12) / ref));
      const tDb = db(total[b]);
      const eDb = db(evoked[b]);
      const [w0, w1] = BANDS[k].win;
      const wi = Array.from(TIMES.keys()).filter((i) => TIMES[i] >= w0 && TIMES[i] <= w1);
      // Average power in the window, then convert to dB (not the mean of dB values).
      const winDb = (p: Float64Array) => 10 * Math.log10(wi.reduce((s, i) => s + p[i], 0) / wi.length / ref);
      return { total: tDb.slice(i0, i1), evoked: eDb.slice(i0, i1), tWin: winDb(total[b]), eWin: winDb(evoked[b]) };
    });
    return { times: Array.from(TIMES.slice(i0, i1)), i0, i1, trials, erp: Array.from(erp.slice(i0, i1)), perBand };
  }, [ongoing, evokedAmp, inducedAmp, nTrials, ready]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Ongoing activity (pink noise + alpha)" value={ongoing} min={0.2} max={2} step={0.1} format={(v) => `× ${v.toFixed(1)}`} onChange={setOngoing} />
      <Slider label="Evoked response" value={evokedAmp} min={0} max={2} step={0.1} format={(v) => `× ${v.toFixed(1)}`} onChange={setEvokedAmp} />
      <Slider label="Induced 40 Hz burst" value={inducedAmp} min={0} max={2} step={0.1} format={(v) => `× ${v.toFixed(1)}`} onChange={setInducedAmp} />
      <Slider label="Number of trials" value={nTrials} min={10} max={MAX_TRIALS} step={10} onChange={setNTrials} />
    </div>
  );
  if (!res) return <div>{controls}<p className="demo-readout">Computing…</p></div>;

  const A = 'var(--accent)';
  const B = 'var(--c-pitfall)';
  const M = 'var(--text-muted)';
  const k = Math.min(trial, nTrials - 1);
  const single = Array.from(res.trials[k].slice(res.i0, res.i1));
  const truth = Array.from(EVOKED.slice(res.i0, res.i1), (v) => evokedAmp * v);
  const bi = KEYS.indexOf(band);
  const pb = res.perBand[bi];
  const zero = res.times.map(() => 0);

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">One trial (trial {k + 1})</div>
          <LinePlot x={res.times} series={[{ y: single, color: A }, { y: truth, color: M, dashed: true }]} yDomain={[-8, 8]} xLabel="Time (s)" yLabel="Amplitude (µV)" vlines={[{ x: 0 }]} height={210} width={420} />
          <button type="button" className="demo-button" onClick={() => setTrial((k + 1) % nTrials)}>Show another trial</button>
        </div>
        <div>
          <div className="demo-panel-title">Average of {nTrials} trials (the ERP)</div>
          <LinePlot x={res.times} series={[{ y: res.erp, color: A }, { y: truth, color: M, dashed: true }]} yDomain={[-5, 5]} xLabel="Time (s)" yLabel="Amplitude (µV)" vlines={[{ x: 0 }]} height={210} width={420} />
        </div>
      </div>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: A }}>data</span>
        <span style={{ ['--sw' as string]: M }}>the evoked response alone (dashed)</span>
      </div>
      <div style={{ marginTop: '0.8rem' }}>
        <Segmented
          label="Power at"
          value={band}
          onChange={setBand}
          options={KEYS.map((key) => ({ value: key, label: `${BANDS[key].f} Hz · ${BANDS[key].short}` }))}
        />
      </div>
      <LinePlot
        title={`Power at ${BANDS[band].f} Hz, dB relative to total power in the baseline`}
        x={res.times}
        series={[{ y: pb.total, color: A }, { y: pb.evoked, color: B }, { y: zero, color: M, dashed: true }]}
        yDomain={[-25, 15]}
        xLabel="Time (s)"
        yLabel="dB"
        vlines={[{ x: 0 }]}
        spans={[{ x0: BANDS[band].win[0], x1: BANDS[band].win[1], color: 'var(--text-muted)' }]}
        height={220}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: A }}>average of single-trial power (total)</span>
        <span style={{ ['--sw' as string]: B }}>power of the average (evoked)</span>
      </div>
      <table className="demo-table">
        <thead>
          <tr>
            <th>Frequency (window)</th>
            <th>Total</th>
            <th>Evoked</th>
          </tr>
        </thead>
        <tbody>
          {KEYS.map((key, b) => (
            <tr key={key}>
              <td>
                {BANDS[key].f} Hz, {BANDS[key].kind} ({BANDS[key].win[0]}–{BANDS[key].win[1]} s)
              </td>
              <td>
                <b>{fmt(res.perBand[b].tWin, 2)}</b> dB
              </td>
              <td>
                <b>{fmt(res.perBand[b].eWin, 2)}</b> dB
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="demo-note">
        Mean power in the shaded window, in dB relative to total power in the baseline (−0.5 to −0.2 s) at the same frequency. Power that
        survives averaging has evoked close to total; power that cancels has evoked far below total.
      </p>
      <CodeBlock code={threeKindsCode({ nTrials })} title="MNE-Python: the same analysis on your own data" note="The demo's trials are simulated; the code applies the same steps to an mne.Epochs object." />
    </div>
  );
}
