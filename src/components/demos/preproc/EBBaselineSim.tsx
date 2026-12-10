/**
 * Baseline explorer, simulated (preprocessing/epoching-baseline). A pre-stimulus difference in
 * condition A either persists (subtraction removes it) or ends at stimulus onset (subtraction moves
 * it into the post-stimulus window, with the opposite sign). Compares no correction, subtraction
 * and regression on the baseline (Alday, 2019).
 */
import { useEffect, useMemo, useState } from 'react';
import { averageOf } from '../../../lib/dsp/epochBaseline';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { EB_N_TRIALS, EB_WINDOW, baselineEstimates, simulateEpochs, type PreKind } from './ebSim';
import { baselineSimCode } from './code/epochingBaseline';

type View = 'none' | 'sub' | 'reg';

const signed = (v: number, d = 2) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);

export default function EBBaselineSim() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [kind, setKind] = useState<PreKind>('ends');
  const [amp, setAmp] = useState(-3);
  const [effect, setEffect] = useState(0);
  const [b0, setB0] = useState(-200);
  const [b1, setB1] = useState(0);
  const [view, setView] = useState<View>('sub');
  const [seed, setSeed] = useState(2);
  const base: [number, number] = [b0 / 1000, Math.max(b1, b0 + 10) / 1000];

  const res = useMemo(() => {
    if (!ready) return null;
    const sim = simulateEpochs(kind, amp, effect, base, seed);
    const est = baselineEstimates(sim);
    const slope = view === 'none' ? 0 : view === 'sub' ? 1 : est.reg.slope;
    const corrected = sim.trials.map((tr, c) => tr.map((x, k) => x.map((v) => v - slope * sim.base[c][k])));
    const avgs = corrected.map((tr) => averageOf(tr));
    const diff = avgs[0].map((v, i) => v - avgs[1][i]);
    return { sim, est, avgs, diff, t: Array.from(sim.times, (v) => v * 1000) };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, kind, amp, effect, base[0], base[1], view, seed]);

  const controls = (
    <div className="demo-controls">
      <Segmented
        label="Pre-stimulus difference in A"
        options={[
          { value: 'ends', label: 'ends at stimulus onset' },
          { value: 'persists', label: 'persists (slow drift)' },
        ]}
        value={kind}
        onChange={setKind}
      />
      <Slider label="Its size" value={amp} min={-5} max={5} step={0.5} unit="µV" onChange={setAmp} />
      <Slider label="True evoked effect (A − B)" value={effect} min={-3} max={3} step={0.5} unit="µV" onChange={setEffect} />
      <Slider label="Baseline start" value={b0} min={-600} max={-20} step={10} unit="ms" onChange={(v) => { setB0(v); if (b1 < v + 10) setB1(v + 10); }} />
      <Slider label="Baseline end" value={b1} min={-590} max={0} step={10} unit="ms" onChange={(v) => { setB1(v); if (v < b0 + 10) setB0(Math.max(-600, v - 10)); }} />
      <Segmented
        label="Correction drawn"
        options={[
          { value: 'none', label: 'none' },
          { value: 'sub', label: 'subtract baseline mean' },
          { value: 'reg', label: 'regression' },
        ]}
        value={view}
        onChange={setView}
      />
      <button className="demo-button" onClick={() => setSeed((s) => s + 1)}>
        New noise
      </button>
    </div>
  );
  const code = <CodeBlock code={baselineSimCode({ kind, amp, effect, base })} note="Simulates the same epochs with MNE's EpochsArray; the printed values match the readouts up to the random noise." />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );
  const { est } = res;
  const row = (label: string, d: { diff: number; se: number }) => (
    <span>
      {label}: <b>{signed(d.diff)} µV</b> (SE {d.se.toFixed(2)})
    </span>
  );
  const spans = [
    { x0: base[0] * 1000, x1: base[1] * 1000, label: 'baseline', color: 'var(--text-muted)' },
    { x0: EB_WINDOW[0] * 1000, x1: EB_WINDOW[1] * 1000, label: 'measured', color: 'var(--accent)' },
  ];
  return (
    <div>
      {controls}
      <LinePlot
        x={res.t}
        height={260}
        yDomain={[-10, 12]}
        xLabel="Time (ms)"
        yLabel="µV"
        spans={spans}
        vlines={[{ x: 0 }]}
        series={[
          { y: Array.from(res.avgs[0]), label: 'A', color: 'var(--accent)' },
          { y: Array.from(res.avgs[1]), label: 'B', color: 'var(--c-decide)' },
          { y: Array.from(res.diff), label: 'A − B', color: 'var(--c-pitfall)', dashed: true },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>condition A</span>
        <span style={{ ['--sw' as string]: 'var(--c-decide)' }}>condition B</span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>A − B (dashed)</span>
      </div>
      <div className="demo-readout">
        <span>
          true evoked difference, {EB_WINDOW[0] * 1000}–{EB_WINDOW[1] * 1000} ms: <b>{signed(effect)} µV</b>
        </span>
        {row('no correction', est.none)}
        {row('baseline subtracted', est.sub)}
        <span>
          regression on the baseline: <b>{signed(est.reg.effect)} µV</b> (slope {est.reg.slope.toFixed(2)})
        </span>
        <span>
          trial-to-trial SD of the window amplitude: <b>{est.sdNone.toFixed(1)} µV</b> uncorrected, <b>{est.sdSub.toFixed(1)} µV</b> subtracted
        </span>
      </div>
      <p className="demo-note">
        Simulated: {EB_N_TRIALS} trials per condition with the same P3-like response, a random offset on every trial (SD 5 µV) and slow background noise. Condition
        A also carries activity that the stimulus did not cause: a ramp before the stimulus that returns to zero by 150 ms, or a shift that lasts the whole epoch.
        The shaded spans are the baseline and the measurement window.
      </p>
      {code}
    </div>
  );
}
