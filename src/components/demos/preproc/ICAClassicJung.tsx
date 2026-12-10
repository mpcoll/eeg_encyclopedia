/**
 * Classic result (Jung et al., 2000), simulated: blink-contaminated trials with a P3. Averaging
 * everything keeps the blinks, rejection loses trials, EOG regression also subtracts the brain signal
 * that reaches the EOG electrode, and ICA removes the blink component while keeping every trial.
 * The reader can also remove other components, including the one carrying the P3.
 */
import { useEffect, useMemo, useState } from 'react';
import { Checkbox, LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { CL_EEG, CL_P3_PATTERN_EEG, clP3, clSimulate } from './icaSim';
import { average, baselineCorrect, fitIca, icaClean, keptByRejection, meanIn, regressEog } from './icaClassic';
import { classicCode } from './code/ica';

type Timing = 'locked' | 'random';
const REJECT_UV = 75;
const COLORS = {
  truth: 'var(--text)',
  none: 'var(--text-muted)',
  reject: 'var(--c-decide)',
  regress: 'var(--c-pitfall)',
  ica: 'var(--accent)',
};

function PatternBars(props: { pattern: number[] }) {
  const W = 110;
  const H = 34;
  const bw = W / props.pattern.length;
  const mx = Math.max(...props.pattern.map(Math.abs)) || 1;
  return (
    <svg viewBox={`0 0 ${W} ${H + 12}`} width={W} height={H + 12} role="img" aria-label="scalp pattern">
      <line x1={0} x2={W} y1={H / 2} y2={H / 2} stroke="var(--border)" />
      {props.pattern.map((v, i) => {
        const h = (Math.abs(v) / mx) * (H / 2 - 1);
        return <rect key={i} x={i * bw + 3} width={bw - 6} y={v >= 0 ? H / 2 - h : H / 2} height={h} fill={v >= 0 ? 'var(--c-pitfall)' : 'var(--accent)'} />;
      })}
      {CL_EEG.map((n, i) => (
        <text key={n} x={i * bw + bw / 2} y={H + 10} className="tick" textAnchor="middle" style={{ fontSize: 8 }}>
          {n}
        </text>
      ))}
    </svg>
  );
}

export default function ICAClassicJung() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [rate, setRate] = useState(0.6);
  const [timing, setTiming] = useState<Timing>('random');
  const [brainAtEog, setBrainAtEog] = useState(0.25);
  const [nTrials, setNTrials] = useState(80);
  const [seed, setSeed] = useState(1);
  const [chan, setChan] = useState<string>('Fz');
  const [manual, setManual] = useState<number[] | null>(null);

  const sim = useMemo(() => {
    if (!ready) return null;
    const s = clSimulate({ nTrials, blinkRate: rate, timeLocked: timing === 'locked', brainAtEog, seed });
    const fit = fitIca(s.data);
    const auto = fit.rEog.indexOf(Math.max(...fit.rEog));
    const kept = keptByRejection(s.data, REJECT_UV);
    const reg = regressEog(s.data);
    return { ...s, fit, auto, kept, reg };
  }, [ready, nTrials, rate, timing, brainAtEog, seed]);
  // A new simulation resets the component selection to the automatic choice.
  useEffect(() => setManual(null), [nTrials, rate, timing, brainAtEog, seed]);

  const drop = manual ?? (sim ? [sim.auto] : []);
  const out = useMemo(() => {
    if (!sim) return null;
    const all = sim.data.map((_, k) => k);
    // Averages with a −200 to 0 ms baseline, as an ERP analysis would use.
    const bl = (a: Float64Array[] | null) => baselineCorrect(a, sim.times);
    return {
      none: bl(average(sim.data, all)),
      reject: bl(average(sim.data, sim.kept)),
      regress: bl(average(sim.reg.data, all)),
      ica: bl(average(icaClean(sim.data, sim.fit, drop), all)),
    };
  }, [sim, drop.join(',')]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Trials with a blink" value={rate} min={0} max={1} step={0.1} format={(v) => `${Math.round(v * 100)}%`} onChange={setRate} />
      <Segmented<Timing>
        label="Blink timing"
        options={[
          { value: 'random', label: 'Anywhere in the epoch' },
          { value: 'locked', label: '300–500 ms after the stimulus' },
        ]}
        value={timing}
        onChange={setTiming}
      />
      <Slider label="P3 reaching the EOG electrode" value={brainAtEog} min={0} max={0.6} step={0.05} format={(v) => `× ${v.toFixed(2)}`} onChange={setBrainAtEog} />
      <Slider label="Trials" value={nTrials} min={40} max={200} step={20} onChange={setNTrials} />
      <div>
        <button type="button" className="demo-button" onClick={() => setSeed((s) => s + 1)}>New random draw</button>
      </div>
    </div>
  );
  const code = <CodeBlock code={classicCode({ nTrials, rate, timeLocked: timing === 'locked', brainAtEog, rejectUv: REJECT_UV })} title="MNE-Python equivalent of the current settings" />;
  if (!sim || !out)
    return (
      <div>
        {controls}
        {code}
      </div>
    );

  const ci = CL_EEG.indexOf(chan as (typeof CL_EEG)[number]);
  const c = ci + 1; // channel 0 is VEOG
  const tMs = sim.times.map((t) => t * 1000);
  const truth = sim.times.map((t) => CL_P3_PATTERN_EEG[ci] * clP3(t));
  const rows = [
    { key: 'none', label: 'No correction', avg: out.none, n: sim.data.length },
    { key: 'reject', label: `Rejection (VEOG > ${REJECT_UV} µV)`, avg: out.reject, n: sim.kept.length },
    { key: 'regress', label: 'EOG regression', avg: out.regress, n: sim.data.length },
    { key: 'ica', label: `ICA (${drop.length} component${drop.length === 1 ? '' : 's'} removed)`, avg: out.ica, n: sim.data.length },
  ] as const;
  const win = (x: ArrayLike<number>) => meanIn(x, sim.times, 0.3, 0.6);
  const rmse = (x: ArrayLike<number>) => Math.sqrt(truth.reduce((s, v, i) => s + (x[i] - v) ** 2, 0) / truth.length);
  const order = sim.fit.rEog.map((_, k) => k).sort((a, b) => sim.fit.rEog[b] - sim.fit.rEog[a]);
  const toggle = (k: number, on: boolean) => setManual(on ? Array.from(new Set([...drop, k])).sort() : drop.filter((d) => d !== k));
  const allY = rows.flatMap((r) => (r.avg ? Array.from(r.avg[c]) : [])).concat(truth);
  const yMax = Math.max(12, Math.ceil(Math.max(...allY) / 5) * 5);
  const yMin = Math.min(-5, Math.floor(Math.min(...allY) / 5) * 5);

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <Segmented<string> label="Channel" options={CL_EEG.map((n) => ({ value: n, label: n }))} value={chan} onChange={setChan} />
          <LinePlot
            x={tMs}
            width={400}
            height={260}
            xLabel="Time (ms)"
            yLabel={`µV at ${chan}`}
            yDomain={[yMin, yMax]}
            spans={[{ x0: 300, x1: 600, color: 'var(--text-muted)' }]}
            vlines={[{ x: 0 }]}
            series={[
              { y: truth, color: COLORS.truth, dashed: true },
              ...rows.filter((r) => r.avg).map((r) => ({ y: Array.from(r.avg![c]), color: COLORS[r.key] })),
            ]}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: COLORS.truth }}>true P3 (dashed)</span>
            {rows.map((r) => (
              <span key={r.key} style={{ ['--sw' as string]: COLORS[r.key] }}>
                {r.label.split(' (')[0]}
                {!r.avg ? ' (no trials left)' : ''}
              </span>
            ))}
          </div>
        </div>
        <div>
          <div className="demo-panel-title">ICA components (sorted by correlation with VEOG)</div>
          <table className="demo-table" style={{ marginTop: 0 }}>
            <thead>
              <tr>
                <th>Remove</th>
                <th>Pattern</th>
                <th>|r| VEOG</th>
                <th>kurtosis</th>
              </tr>
            </thead>
            <tbody>
              {order.map((k) => {
                const pattern = sim.fit.mixing.map((row) => row[k]);
                // Show patterns with their largest weight positive.
                const s = Math.sign(pattern[pattern.map(Math.abs).indexOf(Math.max(...pattern.map(Math.abs)))]) || 1;
                return (
                  <tr key={k}>
                    <td>
                      <Checkbox label={`IC${k}`} checked={drop.includes(k)} onChange={(v) => toggle(k, v)} />
                    </td>
                    <td>
                      <PatternBars pattern={pattern.map((v) => v * s)} />
                    </td>
                    <td>{sim.fit.rEog[k].toFixed(2)}</td>
                    <td>{sim.fit.kurt[k].toFixed(1)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
      <table className="demo-table">
        <thead>
          <tr>
            <th>Method</th>
            <th>Trials</th>
            <th>Fz, 300–600 ms</th>
            <th>Pz, 300–600 ms</th>
            <th>RMS error at {chan}</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>True P3</td>
            <td>–</td>
            <td>{fmt(win(sim.times.map((t) => CL_P3_PATTERN_EEG[1] * clP3(t))), 2)} µV</td>
            <td>{fmt(win(sim.times.map((t) => CL_P3_PATTERN_EEG[3] * clP3(t))), 2)} µV</td>
            <td>–</td>
          </tr>
          {rows.map((r) => (
            <tr key={r.key}>
              <td>{r.label}</td>
              <td>{r.n}</td>
              <td>{r.avg ? `${fmt(win(r.avg[2]), 2)} µV` : '–'}</td>
              <td>{r.avg ? `${fmt(win(r.avg[4]), 2)} µV` : '–'}</td>
              <td>{r.avg ? `${fmt(rmse(r.avg[c]), 2)} µV` : '–'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="demo-note">
        Simulated: {nTrials} trials of 1 s at 100 Hz; channels VEOG, Fp1, Fz, Cz, Pz, Oz. A P3 (10 µV at Pz, peak 450 ms) with fixed scalp weights,
        blinks of 120–180 µV at VEOG falling off towards the back, posterior 10 Hz, frontal 6 Hz and central 20 Hz rhythms with random phases and amplitudes, and 1.5 µV of white noise per channel.
        Regression: one coefficient per channel, cov(EEG, VEOG)/var(VEOG) over all samples. ICA: FastICA on the five EEG channels with all trials
        concatenated; the component most correlated with VEOG is removed unless you choose otherwise.
      </p>
      {code}
    </div>
  );
}
