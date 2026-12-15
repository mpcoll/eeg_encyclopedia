/**
 * The estimator arena: periodogram, Welch and multitaper on a simulated signal whose PSD is known
 * exactly. Each panel shows the truth, the estimate from one realization and the mean over 48
 * realizations; the table gives Monte-Carlo bias, relative SD, resolution and computing time.
 */
import { useDeferredValue, useEffect, useMemo, useState, type ReactNode } from 'react';
import { biasDb, interpDb, medianRelSD, runEstimator, summarize, type EstimatorSpec, type MCRun, type MCSummary } from '../../../lib/dsp/estimatorMC';
import { Checkbox, LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { CS_SFREQ, csRealizations, csTruth } from './csSignal';
import { arenaCode, type CSWindow } from './code/compareSpectral';

const LENGTHS = [2, 4, 8, 16];
const SEGS = [0.5, 1, 2, 4];
const BWS = [0.5, 1, 2, 4];
const R = 64;
const GRID = Array.from({ length: 64 * 16 + 1 }, (_, i) => i / 16); // fine frequency grid for plotting
const FMIN_PLOT = 0.5; // below this, the DC bin (removed by detrending) dominates the plot
const mask = (y: number[]) => y.map((v, i) => (GRID[i] < FMIN_PLOT ? NaN : v));

const WINDOWS: { value: CSWindow; label: string }[] = [
  { value: 'boxcar', label: 'Rectangular' },
  { value: 'hann', label: 'Hann' },
  { value: 'hamming', label: 'Hamming' },
];

interface Result {
  run: MCRun;
  sum: MCSummary;
  single: number[];
  mean: number[];
  relSD: number;
  peak: { db: number; se: number };
  low: { db: number; se: number };
  high: { db: number; se: number };
}

function evaluate(xs: Float64Array[], spec: EstimatorSpec, truth: (f: number) => number): Result {
  const run = runEstimator(xs, CS_SFREQ, spec);
  const sum = summarize(run, truth);
  return {
    run,
    sum,
    single: mask(interpDb(run.freqs, run.psds[0], GRID)),
    mean: mask(interpDb(run.freqs, sum.mean, GRID)),
    relSD: medianRelSD(sum, 2, 55),
    peak: biasDb(sum, run, 10, 10),
    low: biasDb(sum, run, 1, 3),
    high: biasDb(sum, run, 52, 62),
  };
}

const sgn = (v: number, d = 1) => (Number.isFinite(v) ? `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(d)}` : '–');

export default function CSArena() {
  const [ready, setReady] = useState(false);
  const [lenIdx, setLenIdx] = useState(1);
  const [steep, setSteep] = useState(true);
  const [xLog, setXLog] = useState(false);
  const [seed, setSeed] = useState(1);
  const [pgWin, setPgWin] = useState<CSWindow>('boxcar');
  const [segIdx, setSegIdx] = useState(2);
  const [overlap, setOverlap] = useState(0.5);
  const [wWin, setWWin] = useState<CSWindow>('hann');
  const [avg, setAvg] = useState<'mean' | 'median'>('mean');
  const [bwIdx, setBwIdx] = useState(2);
  const [adaptive, setAdaptive] = useState(false);

  useEffect(() => setReady(true), []);

  const seconds = LENGTHS[lenIdx];
  const segSec = Math.min(SEGS[segIdx], seconds);
  const bandwidth = BWS[bwIdx];

  const sim = useDeferredValue(useMemo(() => ({ seconds, steep, seed }), [seconds, steep, seed]));
  const xs = useMemo(() => (ready ? csRealizations(sim.steep, sim.seconds, R, 1000 * sim.seed + sim.seconds) : null), [ready, sim]);
  const truth = useMemo(() => csTruth(sim.steep), [sim.steep]);
  const truthDb = useMemo(() => mask(GRID.map((f) => 10 * Math.log10(truth(f)))), [truth]);

  const pgSpec = useDeferredValue<EstimatorSpec>(useMemo(() => ({ kind: 'periodogram', window: pgWin }), [pgWin]));
  const wSpec = useDeferredValue<EstimatorSpec>(
    useMemo(() => ({ kind: 'welch', segSec, overlap, window: wWin, average: avg }), [segSec, overlap, wWin, avg]),
  );
  const mtSpec = useDeferredValue<EstimatorSpec>(useMemo(() => ({ kind: 'multitaper', bandwidth, adaptive }), [bandwidth, adaptive]));

  const pg = useMemo(() => (xs ? evaluate(xs, pgSpec, truth) : null), [xs, pgSpec, truth]);
  const w = useMemo(() => (xs ? evaluate(xs, wSpec, truth) : null), [xs, wSpec, truth]);
  const mt = useMemo(() => (xs ? evaluate(xs, mtSpec, truth) : null), [xs, mtSpec, truth]);

  const yDomain: [number, number] = sim.steep ? [-75, 15] : [-35, 15];
  const xDomain: [number, number] = [xLog ? 0.5 : 0, 64];

  const panel = (title: string, res: Result | null, controls: ReactNode) => (
    <div style={{ marginTop: '1rem' }}>
      <div className="demo-panel-title">{title}</div>
      <div className="demo-controls" style={{ marginTop: '0.2rem', gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))' }}>{controls}</div>
      {res ? (
        <LinePlot
          x={GRID}
          height={210}
          xLog={xLog}
          xDomain={xDomain}
          yDomain={yDomain}
          xLabel="Frequency (Hz)"
          yLabel="dB re 1 µV²/Hz"
          series={[
            { y: res.single, color: 'var(--border)' },
            { y: truthDb, color: 'var(--text)', dashed: true },
            { y: res.mean, color: 'var(--accent)' },
          ]}
        />
      ) : (
        <p className="demo-note">Computing…</p>
      )}
    </div>
  );

  const rows: [string, string, Result | null][] = [
    ['Periodogram', `${WINDOWS.find((o) => o.value === pgWin)!.label.toLowerCase()} window`, pg],
    ['Welch', `${segSec} s, ${overlap ? '50%' : 'no'} overlap, ${wWin === 'boxcar' ? 'rectangular' : wWin}, ${avg}`, w],
    ['Multitaper', `${bandwidth} Hz${adaptive ? ', adaptive' : ''}`, mt],
  ];

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Data length T" value={lenIdx} min={0} max={LENGTHS.length - 1} step={1} format={(i) => `${LENGTHS[i]} s`} onChange={setLenIdx} />
        <div>
          <Checkbox label="Steep spectrum (40 Hz low-pass)" checked={steep} onChange={setSteep} />
          <Checkbox label="Logarithmic frequency axis" checked={xLog} onChange={setXLog} />
        </div>
        <div>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>New realizations</button>
        </div>
      </div>
      <p className="demo-note">
        Dashed: true PSD. Grey: the estimate from one realization. Blue: the mean of the estimates over {R} realizations, which shows the bias.
      </p>

      {panel(
        'Periodogram (one segment: all the data)',
        pg,
        <Segmented<CSWindow> label="Window" value={pgWin} onChange={setPgWin} options={WINDOWS} />,
      )}
      {panel(
        "Welch's method",
        w,
        <>
          <Slider label="Segment length" value={segIdx} min={0} max={SEGS.length - 1} step={1} format={(i) => `${Math.min(SEGS[i], seconds)} s`} onChange={setSegIdx} />
          <Segmented<string> label="Overlap" value={String(overlap)} onChange={(v) => setOverlap(Number(v))} options={[{ value: '0', label: 'None' }, { value: '0.5', label: '50%' }]} />
          <Segmented<CSWindow> label="Window" value={wWin} onChange={setWWin} options={WINDOWS} />
          <Segmented<'mean' | 'median'> label="Average" value={avg} onChange={setAvg} options={[{ value: 'mean', label: 'Mean' }, { value: 'median', label: 'Median' }]} />
        </>,
      )}
      {panel(
        'Multitaper',
        mt,
        <>
          <Slider label="Bandwidth (full width)" value={bwIdx} min={0} max={BWS.length - 1} step={1} format={(i) => `${BWS[i]} Hz`} onChange={setBwIdx} />
          <Checkbox label="Adaptive weights" checked={adaptive} onChange={setAdaptive} />
        </>,
      )}

      <div style={{ overflowX: 'auto' }} tabIndex={0} role="region" aria-label="Table (scrolls sideways on narrow screens)">
        <table className="demo-table">
          <thead>
            <tr>
              <th>Estimator</th>
              <th>Averages</th>
              <th>Resolution (ENBW)</th>
              <th>Relative SD (1/√K)</th>
              <th>Bias at 10 Hz</th>
              <th>Bias 1–3 Hz</th>
              <th>Bias 52–62 Hz</th>
              <th>Time</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, settings, r]) => (
              <tr key={name}>
                <td>
                  <b>{name}</b>
                  <br />
                  <span className="demo-note">{settings}</span>
                </td>
                {r ? (
                  <>
                    <td>{r.run.k} {name === 'Multitaper' ? (r.run.k > 1 ? 'tapers' : 'taper') : r.run.k > 1 ? 'segments' : 'segment'}</td>
                    <td>{fmt(r.run.enbwHz, 2)} Hz</td>
                    <td>
                      {r.relSD.toFixed(2)} <span className="demo-note">({(1 / Math.sqrt(r.run.k)).toFixed(2)})</span>
                    </td>
                    <td>{sgn(r.peak.db)} ± {r.peak.se.toFixed(1)} dB</td>
                    <td>{sgn(r.low.db)} dB</td>
                    <td>{sgn(r.high.db)} dB</td>
                    <td>{r.run.msPer < 1 ? '< 1' : Math.round(r.run.msPer)} ms</td>
                  </>
                ) : (
                  <td colSpan={7}>…</td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="demo-note">
        Bias: 10·log₁₀ of the mean estimate over the true PSD (± its Monte-Carlo standard error). Relative SD: SD across realizations divided by the mean,
        median over 2–55 Hz, with 1/√K, its value for K independent averages, in brackets. Resolution: equivalent noise bandwidth of the spectral window.
        Time: one estimate in this browser, including the computation of the tapers.
      </p>
      <CodeBlock
        code={arenaCode({ R, seconds, steep, pgWindow: pgWin, welch: { segSec, overlap, window: wWin, average: avg }, mt: { bandwidth, adaptive } })}
        note="The random numbers differ from the demo's, so the Monte-Carlo values agree within their standard errors, not exactly."
      />
    </div>
  );
}
