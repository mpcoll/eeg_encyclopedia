/**
 * Averaging N trials: the signal stays, the noise shrinks as 1/√N. Simulated P1–N1–P3 waveform in
 * independent 1/f noise; the ± average estimates the residual noise without knowing the signal.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { AVG_COMPONENTS, erpWaveform, mean, noiseTrials, plusMinus, rms, rmsDiff, times } from './erAvgSim';
import { sqrtNCode } from './code/erpAveraging';

const SFREQ = 250;
const T = times(SFREQ, -0.2, 0.8);
const COUNTS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
const SIGNAL = erpWaveform(T, AVG_COMPONENTS);
const P3_IDX = T.findIndex((t) => t >= 0.35);

export default function ERAvgSqrtN() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [nIdx, setNIdx] = useState(4);
  const [noise, setNoise] = useState(15);
  const [seed, setSeed] = useState(1);
  const N = COUNTS[nIdx];

  // Unit-RMS noise pool: scaling by the slider keeps the same random draws when the noise changes.
  const pool = useMemo(() => (ready ? noiseTrials(COUNTS[COUNTS.length - 1], T.length, 1, seed) : null), [ready, seed]);

  const res = useMemo(() => {
    if (!pool) return null;
    const trials = pool.map((x) => x.map((v, i) => SIGNAL[i] + noise * v));
    const avg = mean(trials, N);
    const pm = plusMinus(trials, N);
    const curve = COUNTS.map((n) => ({ n, resid: rmsDiff(mean(trials, n), SIGNAL), pm: n >= 2 ? rms(plusMinus(trials, n)) : NaN }));
    return { trials, avg, pm, curve, resid: rmsDiff(avg, SIGNAL), pmRms: rms(pm) };
  }, [pool, N, noise]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Number of trials averaged" value={nIdx} min={0} max={COUNTS.length - 1} step={1} format={(i) => `${COUNTS[i]}`} onChange={setNIdx} />
      <Slider label="Noise in each trial" value={noise} min={5} max={40} step={1} unit="µV RMS" onChange={setNoise} />
      <div>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>New random trials</button>
      </div>
    </div>
  );
  const code = <CodeBlock code={sqrtNCode({ nTrials: N, noiseUv: noise })} title="MNE-Python equivalent of the current settings" />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const A = 'var(--accent)';
  const P = 'var(--c-pitfall)';
  const M = 'var(--text-muted)';
  const singleLim = Math.ceil((3 * noise + 10) / 10) * 10;
  const predicted = noise / Math.sqrt(N);
  const needed = Math.ceil(noise * noise);

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">One single trial</div>
          <LinePlot
            x={T}
            width={400}
            height={220}
            xLabel="Time (s)"
            yLabel="µV"
            yDomain={[-singleLim, singleLim]}
            vlines={[{ x: 0, color: M }]}
            series={[
              { y: Array.from(res.trials[0]), color: P },
              { y: Array.from(SIGNAL), color: 'var(--text)', dashed: true },
            ]}
          />
        </div>
        <div>
          <div className="demo-panel-title">Average of {N} trial{N > 1 ? 's' : ''}</div>
          <LinePlot
            x={T}
            width={400}
            height={220}
            xLabel="Time (s)"
            yLabel="µV"
            yDomain={N === 1 ? [-singleLim, singleLim] : [-14, 18]}
            vlines={[{ x: 0, color: M }]}
            series={[
              { y: Array.from(res.pm), color: M },
              { y: Array.from(res.avg), color: A },
              { y: Array.from(SIGNAL), color: 'var(--text)', dashed: true },
            ]}
          />
        </div>
      </div>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text)' }}>true signal (dashed)</span>
        <span style={{ ['--sw' as string]: P }}>single trial</span>
        <span style={{ ['--sw' as string]: A }}>average</span>
        <span style={{ ['--sw' as string]: M }}>± average (signal cancelled)</span>
      </div>
      <div className="demo-readout">
        <span>
          residual noise <b>{fmt(res.resid, 2)}</b> µV
        </span>
        <span>
          ± average <b>{N >= 2 ? fmt(res.pmRms, 2) : '–'}</b> µV
        </span>
        <span>
          predicted σ/√N <b>{fmt(predicted, 2)}</b> µV
        </span>
        <span>
          P3 peak / residual noise <b>{fmt(SIGNAL[P3_IDX] / res.resid, 2)}</b>
        </span>
      </div>
      <div className="demo-panel-title" style={{ marginTop: '1rem' }}>Residual noise vs number of trials</div>
      <LinePlot
        x={COUNTS}
        xLog
        height={200}
        xLabel="Number of trials (log scale)"
        yLabel="µV RMS"
        yDomain={[0, Math.ceil(noise * 1.1)]}
        vlines={[{ x: N, color: M }]}
        series={[
          { y: COUNTS.map((n) => noise / Math.sqrt(n)), color: 'var(--text)', dashed: true },
          { y: res.curve.map((c) => c.resid), color: A },
          { y: res.curve.map((c) => c.pm), color: M },
        ]}
        dots={res.curve.map((c) => ({ x: c.n, y: c.resid, color: A }))}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text)' }}>σ/√N (dashed)</span>
        <span style={{ ['--sw' as string]: A }}>residual noise of the average</span>
        <span style={{ ['--sw' as string]: M }}>RMS of the ± average</span>
      </div>
      <p className="demo-note">
        Simulated: a P1–N1–P3 waveform (P3 {fmt(SIGNAL[P3_IDX], 2)} µV at 350 ms) plus independent 1/f noise of {noise} µV RMS on every trial, 250 Hz. The
        residual noise is the RMS difference between the average and the true signal over the whole epoch, which only a simulation can measure; the ±
        average estimates it from the data alone. Halving the residual noise takes four times as many trials: reaching 1 µV here would take about {needed}{' '}
        trials.
      </p>
      {code}
    </div>
  );
}
