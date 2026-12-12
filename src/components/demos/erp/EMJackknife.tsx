/**
 * Jackknife vs single-participant scoring of a latency difference (Miller, Patterson & Ulrich, 1998;
 * Ulrich & Miller, 2001; Smulders, 2010). Simulated participants with their own P3 latency; in
 * condition B the P3 is later by a fixed shift. Shows one experiment and, over 300 simulated
 * experiments, how often each method finds the difference.
 */
import { useEffect, useMemo, useState } from 'react';
import { gaussian, rng } from '../../../lib/dsp/random';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import EMStrip from './emStrip';
import CodeBlock from '../CodeBlock';
import { EM_MS } from './emSim';
import { N_EXP, T0, T1, analyse, experiment, jackknifeRun, measureFn, type Measure, type Params } from './emJackknife';
import { jackknifeCode } from './code/erpMeasurement';

/** Latency markers of A and B; when they are within 40 ms one label, right of both lines, names both. */
function latencyLines(la: number, lb: number) {
  const close = Number.isFinite(la) && Number.isFinite(lb) && Math.abs(lb - la) < 0.04;
  const lines: { x: number; label?: string; color: string }[] = [];
  if (Number.isFinite(la)) lines.push({ x: la * 1000, label: close ? (la >= lb ? 'A, B' : undefined) : 'A', color: 'var(--accent)' });
  if (Number.isFinite(lb)) lines.push({ x: lb * 1000, label: close ? (lb > la ? 'A, B' : undefined) : 'B', color: 'var(--c-pitfall)' });
  return lines;
}

export default function EMJackknife() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [nSubj, setNSubj] = useState(16);
  const [nTrials, setNTrials] = useState(30);
  const [noiseSd, setNoiseSd] = useState(20);
  const [shiftMs, setShiftMs] = useState(30);
  const [latSdMs, setLatSdMs] = useState(30);
  const [measure, setMeasure] = useState<Measure>('fal');
  const [seed, setSeed] = useState(1);
  const p: Params = { nSubj, nTrials, noiseSd, shift: shiftMs / 1000, latSd: latSdMs / 1000, measure };

  const one = useMemo(() => {
    if (!ready) return null;
    const { a, b } = experiment(p, gaussian(rng(seed)));
    const r = analyse(a, b, measure);
    const ga = a[0].map((_, j) => a.reduce((s, x) => s + x[j], 0) / a.length);
    const gb = b[0].map((_, j) => b.reduce((s, x) => s + x[j], 0) / b.length);
    const f = measureFn(measure);
    return { r, ga, gb, la: f(ga), lb: f(gb) };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, seed, nSubj, nTrials, noiseSd, shiftMs, latSdMs, measure]);

  // Monte Carlo in batches between frames, so the sliders stay responsive.
  const [mc, setMc] = useState<{ done: number; finished: boolean; sig1: number; sigJ: number; fail1: number } | null>(null);
  useEffect(() => {
    if (!ready) return;
    const run = jackknifeRun(p, N_EXP, gaussian(rng(7000 + seed)));
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const tick = () => {
      if (cancelled) return;
      const r = run.step(25);
      setMc(r);
      if (!r.finished) timer = setTimeout(tick, 0);
    };
    timer = setTimeout(tick, 0);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, seed, nSubj, nTrials, noiseSd, shiftMs, latSdMs, measure]);

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented
          label="Latency measure (window 250–750 ms)"
          value={measure}
          onChange={setMeasure}
          options={[
            { value: 'fal', label: '50% area latency' },
            { value: 'fpl', label: '50% peak latency (onset)' },
          ]}
        />
        <div style={{ alignSelf: 'end' }}>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>New experiment</button>
        </div>
      </div>
      <div className="demo-controls">
        <Slider label="Participants" value={nSubj} min={6} max={40} step={1} onChange={setNSubj} />
        <Slider label="Trials per condition" value={nTrials} min={10} max={160} step={10} onChange={setNTrials} />
        <Slider label="Noise per trial (SD)" value={noiseSd} min={0} max={30} step={1} unit="µV" onChange={setNoiseSd} />
        <Slider label="True latency shift (B − A)" value={shiftMs} min={0} max={60} step={5} unit="ms" onChange={setShiftMs} />
        <Slider label="Latency SD across participants" value={latSdMs} min={0} max={60} step={5} unit="ms" onChange={setLatSdMs} />
      </div>
    </>
  );
  const code = <CodeBlock code={jackknifeCode({ nSubj, nTrials, noiseSd, shiftMs, latSdMs, measure }, seed)} />;
  if (!one || !mc)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const { r } = one;
  const toMs = (v: number[]) => v.map((x) => x * 1000);
  const pStr = (p: number) => (p < 0.001 ? '< .001' : `= ${p.toFixed(3).replace(/^0/, '')}`);
  const mean = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length;
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Grand averages, this experiment (simulated)</div>
          <LinePlot
            x={EM_MS}
            width={400}
            height={240}
            xLabel="Time (ms)"
            yLabel="µV"
            yDomain={[-6, 10]}
            spans={[{ x0: T0 * 1000, x1: T1 * 1000 }]}
            vlines={latencyLines(one.la, one.lb)}
            series={[
              { y: Array.from(one.ga), color: 'var(--accent)' },
              { y: Array.from(one.gb), color: 'var(--c-pitfall)' },
            ]}
          />
        </div>
        <div>
          <div className="demo-panel-title">Latency difference per participant</div>
          <EMStrip
            yLabel="B − A latency (ms)"
            refLine={{ y: shiftMs, label: 'true shift' }}
            groups={[
              { label: 'single-participant scores', values: toMs(r.d).filter(Number.isFinite), color: 'var(--c-decide)' },
              { label: 'retrieved from jackknife', values: toMs(r.retrieved), color: 'var(--c-choose)' },
            ]}
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          single participants: mean <b>{fmt(mean(toMs(r.d)), 3)}</b> ms,{' '}
          {r.single ? (
            <>
              t({r.single.df}) = <b>{fmt(r.single.t, 3)}</b>, p <b>{pStr(r.single.p)}</b>
            </>
          ) : (
            <b>latency undefined for some participants</b>
          )}
        </span>
        <span>
          jackknife: <b>{fmt((one.lb - one.la) * 1000, 3)}</b> ms on the grand averages,{' '}
          {r.jk ? (
            <>
              corrected t({r.jk.df}) = <b>{fmt(r.jk.t, 3)}</b>, p <b>{pStr(r.jkP)}</b> (uncorrected t would be {fmt(r.jk.tUncorrected, 3)})
            </>
          ) : (
            <b>undefined</b>
          )}
        </span>
      </div>
      <div className="demo-readout">
        <span>
          over {mc.done === N_EXP ? N_EXP : `${mc.done} of ${N_EXP}`} simulated experiments, p &lt; .05 in: single participants <b>{Math.round(mc.sig1 * 100)}%</b>
          {mc.fail1 > 0 ? ` (${mc.fail1} experiments had an undefined latency)` : ''}, jackknife <b>{Math.round(mc.sigJ * 100)}%</b>
          {shiftMs === 0 ? ' (no true shift: these are false positives)' : ''}
        </span>
      </div>
      {code}
    </div>
  );
}
