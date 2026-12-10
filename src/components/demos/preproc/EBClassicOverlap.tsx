/**
 * Classic result (Woldorff, 1993): overlap from adjacent trials. With short stimulus-onset
 * asynchronies (SOAs), the responses to the previous and next stimuli fall inside each epoch. Their
 * expected contribution to the average is the response convolved with the distribution of the
 * neighbouring onsets, so jitter smears the overlap but does not remove it, and conditions with
 * different SOAs get different distortions. Simulated, noise-free (the expectation).
 */
import { useEffect, useMemo, useState } from 'react';
import { baselineCorrect, expectedOverlap, windowMean } from '../../../lib/dsp/epochBaseline';
import { Checkbox, LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { overlapCode } from './code/epochingBaseline';

const FS = 250;
const TMIN = -0.3;
const TMAX = 0.8;
export const LONG_SOA: [number, number] = [1.6, 1.8];
const WIN: [number, number] = [0.3, 0.5];
const show = (v: number) => (Math.abs(v) < 0.005 ? '0.00' : (v > 0 ? '+' : '−') + Math.abs(v).toFixed(2));

/** Response to one stimulus (µV): P1, N1 and a P3-like positivity; zero before onset. */
export function overlapErp(t: number): number {
  if (t < 0 || t > 1.2) return 0;
  const g = (mu: number, sd: number) => Math.exp(-((t - mu) ** 2) / (2 * sd * sd));
  return 2 * g(0.1, 0.02) - 4 * g(0.17, 0.025) + 6 * g(0.35, 0.08);
}

export function overlapAverages(soaMin: number, soaMax: number, base: boolean) {
  const n = Math.round((TMAX - TMIN) * FS) + 1;
  const times = Float64Array.from({ length: n }, (_, i) => TMIN + i / FS);
  const truth = times.map(overlapErp);
  let baseOverlap = 0;
  const mk = (a: number, b: number, keep = false) => {
    const ov = expectedOverlap(overlapErp, times, a, b, 3, 3, 120);
    if (keep) baseOverlap = windowMean(ov, times, -0.2, 0);
    const avg = truth.map((v, i) => v + ov[i]);
    return base ? baselineCorrect(avg, times, -0.2, 0) : avg;
  };
  const A = mk(soaMin, soaMax, true);
  const B = mk(LONG_SOA[0], LONG_SOA[1]);
  const T = base ? baselineCorrect(truth, times, -0.2, 0) : truth;
  return { times, truth: T, A, B, baseOverlap, dWin: windowMean(A, times, WIN[0], WIN[1]) - windowMean(B, times, WIN[0], WIN[1]), trueWin: windowMean(T, times, WIN[0], WIN[1]) };
}

export default function EBClassicOverlap() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [soa, setSoa] = useState(0.5);
  const [jit, setJit] = useState(0.2);
  const [base, setBase] = useState(true);
  const res = useMemo(() => (ready ? overlapAverages(soa, soa + jit, base) : null), [ready, soa, jit, base]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Shortest SOA (A)" value={soa} min={0.2} max={1.2} step={0.05} unit="s" onChange={setSoa} />
      <Slider label="Jitter range" value={jit} min={0} max={0.6} step={0.05} unit="s" format={(v) => v.toFixed(2)} onChange={setJit} />
      <Checkbox label="Baseline −200 to 0 ms" checked={base} onChange={setBase} />
    </div>
  );
  const code = <CodeBlock code={overlapCode({ soaMin: soa, soaMax: soa + jit, base })} note="Builds a continuous recording with a response at every stimulus and averages MNE epochs; with 3000 stimuli per condition the printed values are within a few hundredths of a µV of the readouts." />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );
  const t = Array.from(res.times, (v) => v * 1000);
  return (
    <div>
      {controls}
      <LinePlot
        x={t}
        height={260}
        yDomain={[-6, 10]}
        xLabel="Time from the stimulus (ms)"
        yLabel="µV"
        vlines={[{ x: 0 }]}
        spans={[
          ...(base ? [{ x0: -200, x1: 0, label: 'baseline', color: 'var(--text-muted)' }] : []),
          { x0: WIN[0] * 1000, x1: WIN[1] * 1000, label: 'measured', color: 'var(--c-decide)' },
        ]}
        series={[
          { y: Array.from(res.truth), color: 'var(--text)', dashed: true },
          { y: Array.from(res.B), color: 'var(--accent)' },
          { y: Array.from(res.A), color: 'var(--c-pitfall)' },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text)' }}>response to one stimulus (dashed)</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>
          average, condition B (SOA {LONG_SOA[0]}–{LONG_SOA[1]} s)
        </span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>
          average, condition A (SOA {soa.toFixed(2)}–{(soa + jit).toFixed(2)} s)
        </span>
      </div>
      <div className="demo-readout">
        <span>
          A − B, {WIN[0] * 1000}–{WIN[1] * 1000} ms: <b>{show(res.dWin)} µV</b> (true difference 0: the same response in both conditions)
        </span>
        <span>
          overlap in condition A’s average from −200 to 0 ms: <b>{show(res.baseOverlap)} µV</b>
        </span>
      </div>
      <p className="demo-note">
        Simulated and noise-free: the expected average, computed as the response plus the responses to the three previous and three next stimuli, each convolved
        with the distribution of their onsets (uniform SOAs). Condition B’s neighbours fall outside the epoch, so its average is the response itself (the dashed line lies under it).
      </p>
      {code}
    </div>
  );
}
