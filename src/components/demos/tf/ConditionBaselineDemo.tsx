/**
 * Per-condition vs shared baseline. Two simulated conditions differ in pre-stimulus alpha power
 * (e.g. attention) but reach the same alpha power after the stimulus.
 */
import { useMemo, useState } from 'react';
import { morletKernel, tfrKernels } from '../../../lib/dsp/kernels';
import { gaussian, rng } from '../../../lib/dsp/random';
import { bandNoise, colouredNoise, timeVector } from '../../../lib/dsp/simulate';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented, Slider } from '../ui';
import { SIMULATED_NOTE, conditionBaselineCode } from './code/baselines';

const fix1 = (v: number) => (Math.abs(v) < 0.05 ? 0 : v).toFixed(1);

const SFREQ = 200;
const TIMES = timeVector(SFREQ, -1.5, 2);
const N = TIMES.length;
const N_TRIALS = 100;
const BASELINE: [number, number] = [-0.8, -0.3];
const VIEW: [number, number] = [-1, 1.6];
const KERNEL = morletKernel(SFREQ, 10, 7);

type Approach = 'raw' | 'condition' | 'shared';

const smoothstep = (x: number) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));

/** Alpha power over time: condition A goes from 1 to 0.3; B from `pre` to 0.3. */
function simulate(pre: number, seed: number): Float64Array {
  const rand = rng(seed);
  const randn = gaussian(rand);
  const ampPost = Math.sqrt(0.3);
  const env = Float64Array.from(TIMES, (t) => {
    const k = smoothstep((t - 0.1) / 0.25) - smoothstep((t - 1.0) / 0.3);
    return Math.sqrt(pre) * (1 - k) + ampPost * k;
  });
  const trials = Array.from({ length: N_TRIALS }, () => {
    const x = colouredNoise(N, 1, randn);
    const a = bandNoise(N, SFREQ, 8.5, 11.5, randn);
    for (let i = 0; i < N; i++) x[i] = 0.6 * x[i] + 1.6 * env[i] * a[i];
    return x;
  });
  return tfrKernels(trials, [KERNEL]).power[0];
}

export default function ConditionBaselineDemo() {
  const [approach, setApproach] = useState<Approach>('condition');
  const [preB, setPreB] = useState(2);

  const powA = useMemo(() => simulate(1, 3), []);
  const powB = useMemo(() => simulate(preB, 4), [preB]);

  const res = useMemo(() => {
    const idx: number[] = [];
    TIMES.forEach((t, i) => t >= BASELINE[0] && t <= BASELINE[1] && idx.push(i));
    const base = (p: Float64Array) => idx.reduce((s, i) => s + p[i], 0) / idx.length;
    const bA = base(powA);
    const bB = base(powB);
    const shared = (bA + bB) / 2;
    const conv = (p: Float64Array, b: number) =>
      approach === 'raw' ? Array.from(p) : Array.from(p, (v) => 10 * Math.log10(v / (approach === 'shared' ? shared : b)));
    const a = conv(powA, bA);
    const b = conv(powB, bB);
    const i0 = TIMES.findIndex((t) => t >= VIEW[0]);
    const i1 = TIMES.findIndex((t) => t > VIEW[1]);
    const times = Array.from(TIMES.slice(i0, i1));
    const ya = a.slice(i0, i1);
    const yb = b.slice(i0, i1);
    const diff = yb.map((v, i) => v - ya[i]);
    const meanIn = (y: number[], t0: number, t1: number) => {
      const v = y.filter((_, i) => times[i] >= t0 && times[i] <= t1);
      return v.reduce((s, x) => s + x, 0) / v.length;
    };
    return { times, ya, yb, diff, pre: meanIn(diff, BASELINE[0], BASELINE[1]), post: meanIn(diff, 0.5, 0.9) };
  }, [powA, powB, approach]);

  const unit = approach === 'raw' ? 'power (a.u.)' : 'dB';
  const yDom: [number, number] = approach === 'raw' ? [0, Math.max(...res.yb, ...res.ya) * 1.1] : [-10, 5];
  const zero = res.times.map(() => 0);
  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0, marginBottom: '0.6rem' }}>
        <Segmented<Approach>
          label="Baseline"
          value={approach}
          onChange={setApproach}
          options={[
            { value: 'raw', label: 'None (raw power)' },
            { value: 'condition', label: 'Each condition its own' },
            { value: 'shared', label: 'Shared (mean of both)' },
          ]}
        />
      </div>
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">10 Hz power in each condition</div>
          <LinePlot
            x={res.times}
            series={[{ y: res.ya, color: 'var(--accent)' }, { y: res.yb, color: 'var(--c-pitfall)' }, ...(approach === 'raw' ? [] : [{ y: zero, color: 'var(--text-muted)', dashed: true }])]}
            yDomain={yDom}
            xLabel="Time (s)"
            yLabel={unit}
            spans={[{ x0: BASELINE[0], x1: BASELINE[1], color: 'var(--text-muted)', label: 'baseline' }]}
            vlines={[{ x: 0 }]}
            height={220}
            width={420}
          />
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>condition A</span>
            <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>condition B (more pre-stimulus alpha)</span>
          </div>
        </div>
        <div>
          <div className="demo-panel-title">Difference B − A</div>
          <LinePlot
            x={res.times}
            series={[{ y: res.diff, color: 'var(--c-decide)' }, { y: zero, color: 'var(--text-muted)', dashed: true }]}
            yDomain={approach === 'raw' ? undefined : [-6, 6]}
            xLabel="Time (s)"
            yLabel={unit}
            spans={[{ x0: 0.5, x1: 0.9, color: 'var(--c-decide)', label: 'after' }]}
            vlines={[{ x: 0 }]}
            height={220}
            width={420}
          />
        </div>
      </div>
      <Slider label="Pre-stimulus alpha power in B, relative to A" value={preB} min={1} max={3} step={0.25} format={(v) => `× ${v.toFixed(2)}`} onChange={setPreB} />
      <div className="demo-readout">
        <span>difference before the stimulus <b>{approach === 'raw' ? res.pre.toPrecision(2) : fix1(res.pre)}</b> {unit}</span>
        <span>after (0.5–0.9 s) <b>{approach === 'raw' ? res.post.toPrecision(2) : fix1(res.post)}</b> {unit}</span>
        <span>true post-stimulus alpha power: identical in A and B</span>
      </div>
      <CodeBlock code={conditionBaselineCode(approach)} title="MNE-Python: the same analysis on your own epochs" note={SIMULATED_NOTE} />
    </div>
  );
}
