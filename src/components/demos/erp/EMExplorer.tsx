/**
 * Measuring one ERP: peak, local peak, mean amplitude, area, fractional area latency and fractional
 * peak latency in a chosen window, on a simulated average of N noisy trials; and the bias of peak vs
 * mean amplitude as a function of the number of trials (average of 400 simulated averages).
 */
import { useEffect, useMemo, useState } from 'react';
import {
  area,
  fractionalAreaLatency,
  fractionalPeakLatency,
  localPeak,
  meanAmplitude,
  peak,
  type Polarity,
} from '../../../lib/dsp/erpMeasures';
import { gaussian, rng } from '../../../lib/dsp/random';
import { Checkbox, LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { EM_MS, EM_TIMES, emAverage, emWaveform } from './emSim';
import { explorerCode } from './code/erpMeasurement';

const TRIALS = [5, 10, 20, 40, 80, 160, 320];
const REPS = 400;
type Comp = 'P3' | 'N1';
const DEFAULT_WIN: Record<Comp, [number, number]> = { P3: [300, 600], N1: [70, 130] };

function measures(x: ArrayLike<number>, t0: number, t1: number, pol: Polarity, frac: number) {
  const pk = peak(x, EM_TIMES, t0, t1, pol);
  return {
    peak: pk,
    local: localPeak(x, EM_TIMES, t0, t1, pol, 3),
    mean: meanAmplitude(x, EM_TIMES, t0, t1),
    area: area(x, EM_TIMES, t0, t1, pol === 'pos' ? 'positive' : 'negative') * 1000, // µV·ms
    fal: fractionalAreaLatency(x, EM_TIMES, t0, t1, frac, pol),
    fpl: fractionalPeakLatency(x, EM_TIMES, t0, t1, frac, pol),
  };
}

export default function EMExplorer() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [comp, setComp] = useState<Comp>('P3');
  const [win, setWin] = useState<[number, number]>(DEFAULT_WIN.P3);
  const [trialIdx, setTrialIdx] = useState(3);
  const [noiseSd, setNoiseSd] = useState(15);
  const [frac, setFrac] = useState(0.5);
  const [seed, setSeed] = useState(1);
  const [showBias, setShowBias] = useState(true);
  const nTrials = TRIALS[trialIdx];
  const pol: Polarity = comp === 'P3' ? 'pos' : 'neg';
  const [t0, t1] = [win[0] / 1000, win[1] / 1000];

  const truth = useMemo(() => emWaveform(), []);
  const res = useMemo(() => {
    if (!ready) return null;
    const x = emAverage(truth, nTrials, noiseSd, gaussian(rng(seed)));
    return { x, m: measures(x, t0, t1, pol, frac), mt: measures(truth, t0, t1, pol, frac) };
  }, [ready, truth, nTrials, noiseSd, seed, t0, t1, pol, frac]);

  // Bias: average peak and mean amplitude over REPS simulated averages, for each number of trials.
  const bias = useMemo(() => {
    if (!ready || !showBias) return null;
    const randn = gaussian(rng(1000 + seed));
    return TRIALS.map((n) => {
      let sp = 0;
      let sm = 0;
      for (let r = 0; r < REPS; r++) {
        const x = emAverage(truth, n, noiseSd, randn);
        sp += peak(x, EM_TIMES, t0, t1, pol).amplitude;
        sm += meanAmplitude(x, EM_TIMES, t0, t1);
      }
      return { n, peak: sp / REPS, mean: sm / REPS };
    });
  }, [ready, showBias, truth, noiseSd, seed, t0, t1, pol]);

  const setComponent = (c: Comp) => {
    setComp(c);
    setWin(DEFAULT_WIN[c]);
  };
  const controls = (
    <>
      <div className="demo-controls">
        <Segmented label="Component" value={comp} onChange={setComponent} options={[{ value: 'P3', label: 'P3 (positive)' }, { value: 'N1', label: 'N1 (negative)' }]} />
        <div style={{ alignSelf: 'end' }}>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>New noise sample</button>
        </div>
      </div>
      <div className="demo-controls">
        <Slider label="Window start" value={win[0]} min={-100} max={win[1] - 20} step={10} unit="ms" onChange={(v) => setWin([v, win[1]])} />
        <Slider label="Window end" value={win[1]} min={win[0] + 20} max={800} step={10} unit="ms" onChange={(v) => setWin([win[0], v])} />
        <Slider label="Trials in the average" value={trialIdx} min={0} max={TRIALS.length - 1} step={1} format={(i) => `${TRIALS[i]}`} onChange={setTrialIdx} />
        <Slider label="Noise per trial (SD)" value={noiseSd} min={0} max={30} step={1} unit="µV" onChange={setNoiseSd} />
        <Slider label="Fraction for the latency measures" value={frac} min={0.1} max={0.9} step={0.05} format={(v) => `${Math.round(v * 100)}%`} onChange={setFrac} />
      </div>
    </>
  );
  const code = <CodeBlock code={explorerCode({ comp, t0, t1, nTrials, noiseSd, frac }, seed)} />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const { x, m, mt } = res;
  const A = 'var(--accent)';
  const meanLine = EM_MS.map((ms) => (ms >= win[0] && ms <= win[1] ? m.mean : NaN));
  // The window, FAL and onset are named in the legend: labels drawn at the top of the plot collide.
  const vl: { x: number; color: string }[] = [];
  if (Number.isFinite(m.fal)) vl.push({ x: m.fal * 1000, color: 'var(--c-decide)' });
  if (Number.isFinite(m.fpl)) vl.push({ x: m.fpl * 1000, color: 'var(--c-math)' });
  const dots = [{ x: m.peak.latency * 1000, y: m.peak.amplitude, color: 'var(--c-pitfall)' }];
  if (m.local && m.local.index !== m.peak.index) dots.push({ x: m.local.latency * 1000, y: m.local.amplitude, color: 'var(--c-choose)' });
  const ms = (v: number) => (Number.isFinite(v) ? `${Math.round(v * 1000)} ms` : 'none');
  const pct = Math.round(frac * 100);
  const rows: [string, string, string][] = [
    ['Peak amplitude (latency)', `${fmt(m.peak.amplitude, 2)} µV (${ms(m.peak.latency)})`, `${fmt(mt.peak.amplitude, 2)} µV (${ms(mt.peak.latency)})`],
    [
      'Local peak (k = 3)',
      m.local ? `${fmt(m.local.amplitude, 2)} µV (${ms(m.local.latency)})` : 'none in window',
      mt.local ? `${fmt(mt.local.amplitude, 2)} µV (${ms(mt.local.latency)})` : 'none in window',
    ],
    ['Mean amplitude', `${fmt(m.mean, 2)} µV`, `${fmt(mt.mean, 2)} µV`],
    [`${pol === 'pos' ? 'Positive' : 'Negative'} area`, `${fmt(m.area, 3)} µV·ms`, `${fmt(mt.area, 3)} µV·ms`],
    [`${pct}% fractional area latency`, ms(m.fal), ms(mt.fal)],
    [`${pct}% peak latency (onset)`, ms(m.fpl), ms(mt.fpl)],
  ];
  const atN = bias?.find((b) => b.n === nTrials);

  return (
    <div>
      {controls}
      <LinePlot
        x={EM_MS}
        xLabel="Time (ms); shaded: measurement window"
        yLabel="µV"
        yDomain={[-9, 13]}
        height={260}
        spans={[{ x0: win[0], x1: win[1] }]}
        vlines={vl}
        dots={dots}
        series={[
          { y: Array.from(truth), color: 'var(--text-muted)', dashed: true },
          { y: Array.from(x), color: A },
          { y: meanLine, color: 'var(--c-choose)' },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: A }}>average of {nTrials} trials (simulated)</span>
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>noise-free waveform</span>
        <span style={{ ['--sw' as string]: 'var(--c-choose)' }}>mean amplitude</span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>peak (dot)</span>
        <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>{pct}% area latency (FAL)</span>
        <span style={{ ['--sw' as string]: 'var(--c-math)' }}>{pct}% peak latency (onset)</span>
      </div>
      <table className="demo-table">
        <thead>
          <tr>
            <th style={{ textAlign: 'left' }}>Measure</th>
            <th style={{ textAlign: 'right' }}>This average</th>
            <th style={{ textAlign: 'right' }}>Noise-free</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r[0]}>
              <td>{r[0]}</td>
              <td style={{ textAlign: 'right', fontFamily: 'var(--font-mono)' }}>{r[1]}</td>
              <td style={{ textAlign: 'right', fontFamily: 'var(--font-mono)' }}>{r[2]}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div style={{ marginTop: '1rem' }}>
        <Checkbox label={`Show the bias: average of ${REPS} simulated averages per number of trials`} checked={showBias} onChange={setShowBias} />
      </div>
      {bias && atN && (
        <>
          <LinePlot
            x={TRIALS}
            xLog
            xDomain={[5, 320]}
            xLabel="Trials in each average"
            yLabel="µV"
            height={200}
            dots={[
              { x: nTrials, y: atN.peak, color: 'var(--c-pitfall)' },
              { x: nTrials, y: atN.mean, color: 'var(--c-choose)' },
            ]}
            series={[
              { y: bias.map((b) => b.peak), color: 'var(--c-pitfall)' },
              { y: TRIALS.map(() => mt.peak.amplitude), color: 'var(--c-pitfall)', dashed: true },
              { y: bias.map((b) => b.mean), color: 'var(--c-choose)' },
              { y: TRIALS.map(() => mt.mean), color: 'var(--c-choose)', dashed: true },
            ]}
          />
          <div className="demo-readout">
            <span>
              with {nTrials} trials, peak amplitude averages <b>{fmt(atN.peak, 3)}</b> µV (true {fmt(mt.peak.amplitude, 3)}): bias{' '}
              <b>{atN.peak - mt.peak.amplitude >= 0 ? '+' : ''}{fmt(atN.peak - mt.peak.amplitude, 2)}</b> µV
            </span>
            <span>
              mean amplitude averages <b>{fmt(atN.mean, 3)}</b> µV (true {fmt(mt.mean, 3)}): bias{' '}
              <b>{atN.mean - mt.mean >= 0 ? '+' : ''}{fmt(atN.mean - mt.mean, 2)}</b> µV
            </span>
          </div>
          <p className="demo-note">Solid: average of the estimates; dashed: the noise-free value. Peak amplitude moves away from zero as noise grows (fewer trials); mean amplitude does not.</p>
        </>
      )}
      {code}
    </div>
  );
}
