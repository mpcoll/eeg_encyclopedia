/**
 * Classic result (Luck & Gaspelin, 2017), simulated: null experiments in which each participant's
 * trials are split at random into two "conditions" of 512 and 128 trials. The same paired t-test on
 * a 100 ms mean-amplitude window is run with the window and electrode fixed a priori, chosen from
 * the collapsed (both-condition) grand average, or chosen where the grand-average difference is
 * largest. Mirrored in Python by windowsCode() in code/erpMeasurement.ts.
 */
import { useEffect, useState } from 'react';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { COLORS, LABELS, N_EXP, W_MS, WIDTH, windowsRun, type Experiment, type Strategy } from './emWindows';
import { windowsCode } from './code/erpMeasurement';

function Bars(props: { rates: Record<Strategy, number>; n: number }) {
  const W = 400;
  const H = 200;
  const m = { top: 18, right: 52, bottom: 30, left: 150 };
  const keys = Object.keys(props.rates) as Strategy[];
  const ciOf = (r: number) => 1.96 * Math.sqrt((r * (1 - r)) / props.n);
  const max = Math.max(0.1, ...keys.map((k) => props.rates[k] + ciOf(props.rates[k]) + 0.02));
  const sx = (v: number) => m.left + (v / max) * (W - m.left - m.right);
  const bh = (H - m.top - m.bottom) / keys.length;
  const ticks = [0, 0.05, ...[0.2, 0.4, 0.6, 0.8, 1].filter((v) => v <= max)];
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="false-positive rate per strategy">
      {ticks.map((v) => (
        <g key={v}>
          {v === 0.05 ? (
            <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} stroke="var(--text-muted)" strokeDasharray="4 3" />
          ) : (
            <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} className="grid" />
          )}
          <text x={sx(v)} y={v === 0.05 ? m.top - 5 : H - m.bottom + 14} className="tick" textAnchor="middle">{Math.round(v * 100)}%</text>
        </g>
      ))}
      {keys.map((k, j) => {
        const r = props.rates[k];
        const ci = ciOf(r);
        const y = m.top + j * bh + bh * 0.2;
        return (
          <g key={k}>
            <text x={m.left - 8} y={y + bh * 0.35} className="tick" textAnchor="end">{LABELS[k]}</text>
            <rect x={sx(0)} y={y} width={sx(r) - sx(0)} height={bh * 0.6} fill={COLORS[k]} opacity={0.8} />
            <line x1={sx(Math.max(0, r - ci))} x2={sx(r + ci)} y1={y + bh * 0.3} y2={y + bh * 0.3} stroke="var(--text)" strokeWidth={1.2} />
            <text x={sx(r + ci) + 5} y={y + bh * 0.42} className="tick">{(r * 100).toFixed(1)}%</text>
          </g>
        );
      })}
      <text x={(m.left + W - m.right) / 2} y={H - 2} className="label" textAnchor="middle">null experiments with p &lt; .05</text>
    </svg>
  );
}

export default function EMClassicWindows() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [nSubj, setNSubj] = useState(12);
  const [nElec, setNElec] = useState(10);
  const [noiseSd, setNoiseSd] = useState(20);
  const [seed, setSeed] = useState(1);

  // Run the experiments in batches between frames so the page stays responsive.
  const [res, setRes] = useState<{ done: number; finished: boolean; example: Experiment | null; rates: Record<Strategy, number> } | null>(null);
  useEffect(() => {
    if (!ready) return;
    const run = windowsRun(nSubj, nElec, noiseSd, N_EXP, seed * 7919);
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const tick = () => {
      if (cancelled) return;
      const r = run.step(50);
      setRes({ ...r, rates: { ...r.rates } });
      if (!r.finished) timer = setTimeout(tick, 0);
    };
    timer = setTimeout(tick, 0);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [ready, nSubj, nElec, noiseSd, seed]);

  const controls = (
    <>
      <div className="demo-controls">
        <Slider label="Participants" value={nSubj} min={8} max={40} step={1} onChange={setNSubj} />
        <Slider label="Electrodes to choose from" value={nElec} min={1} max={16} step={1} onChange={setNElec} />
        <Slider label="Noise per trial (SD)" value={noiseSd} min={5} max={40} step={1} unit="µV" onChange={setNoiseSd} />
      </div>
      <div style={{ marginTop: '0.6rem' }}>
        <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>New set of {N_EXP} experiments</button>
      </div>
    </>
  );
  const code = <CodeBlock code={windowsCode({ nSubj, nElec, noiseSd, nExp: N_EXP }, seed)} />;
  if (!res || !res.example)
    return (
      <div>
        {controls}
        <p className="demo-readout">Simulating {N_EXP} experiments…</p>
        {code}
      </div>
    );

  const ex = res.example;
  const n = res.done;
  const e = ex.choice.difference.e;
  const spans = (Object.keys(ex.choice) as Strategy[])
    .filter((s) => s === 'difference' || ex.choice[s].e === e)
    .map((s) => ({ x0: (ex.choice[s].c - WIDTH / 2) * 1000, x1: (ex.choice[s].c + WIDTH / 2) * 1000, color: COLORS[s] }));
  const pStr = (p: number) => (p < 0.001 ? '< .001' : `= ${p.toFixed(3).replace(/^0/, '')}`);
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">First experiment: electrode {e + 1} of {nElec}</div>
          <LinePlot
            x={W_MS}
            width={400}
            height={220}
            xLabel="Time (ms)"
            yLabel="µV"
            xDomain={[-200, 550]}
            spans={spans}
            series={[
              { y: Array.from(ex.gA[e]), color: 'var(--text-muted)' },
              { y: Array.from(ex.gB[e]), color: 'var(--c-decide)' },
            ]}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>‘non-repetitions’ (512 trials)</span>
            <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>‘repetitions’ (128 trials)</span>
          </div>
          <p className="demo-note">
            This is the electrode where the grand-average difference is largest. Shaded: the 100 ms window chosen from the difference (red)
            {spans.length > 1 ? ', and the other strategies’ windows when they use this electrode' : ''}. p {pStr(ex.p.difference)} with the window chosen
            from the difference, p {pStr(ex.p.apriori)} a priori (electrode 1, 150–250 ms), p {pStr(ex.p.collapsed)} with the collapsed localizer.
          </p>
        </div>
        <div>
          <div className="demo-panel-title">False positives over {n === N_EXP ? N_EXP : `${n} of ${N_EXP}`} null experiments</div>
          <Bars rates={res.rates} n={n} />
          <div className="demo-readout">
            <span>
              a priori <b>{fmt(res.rates.apriori * 100, 2)}%</b>
            </span>
            <span>
              collapsed localizer <b>{fmt(res.rates.collapsed * 100, 2)}%</b>
            </span>
            <span>
              chosen from the difference <b>{fmt(res.rates.difference * 100, 2)}%</b>
            </span>
          </div>
          <p className="demo-note">Dashed line: the nominal 5%. Error bars: 95% binomial intervals.</p>
        </div>
      </div>
      {code}
    </div>
  );
}
