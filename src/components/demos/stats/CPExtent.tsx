/**
 * cluster-permutation: simulated experiments with an effect of known extent (300–500 ms). Where do
 * the significant clusters start and end? Cluster extent is not effect extent.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { gaussian, rng } from '../../../lib/dsp/random';
import { clusterPermTest1samp, tThreshold, timeAdjacency } from '../../../lib/dsp/massUnivariate';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented, Slider } from '../ui';
import { cpExtentCode } from './code/statsPy';
import { NullHistogram, useDebounced } from './statsShared';

const N_EXP = 100;
const N_PERM = 500;
const DT = 0.005;
const TIMES = Array.from({ length: 161 }, (_, i) => i * DT);
const NOISE_SD = 2;

/** Gaussian smoothing with reflected edges (as scipy.ndimage.gaussian_filter1d, mode 'reflect'). */
function smooth(x: Float64Array, sigma: number): Float64Array {
  if (sigma <= 0) return x;
  const r = Math.ceil(4 * sigma);
  const k = Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * sigma * sigma)));
  const s = k.reduce((a, b) => a + b, 0);
  const n = x.length;
  const refl = (i: number) => {
    while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - i - 1;
    return i;
  };
  return Float64Array.from(x, (_, i) => {
    let acc = 0;
    for (let j = -r; j <= r; j++) acc += (k[j + r] / s) * x[refl(i + j)];
    return acc;
  });
}

export function effectShape(amp: number): number[] {
  return TIMES.map((t) => (t > 0.3 + 1e-9 && t < 0.5 - 1e-9 ? amp * Math.sin((Math.PI * (t - 0.3)) / 0.2) ** 2 : 0));
}

function simulate(e: number, amp: number, n: number, smoothMs: number): Float64Array[] {
  const g = gaussian(rng(100 + e));
  const eff = effectShape(amp);
  return Array.from({ length: n }, () => {
    let z: Float64Array = Float64Array.from(TIMES, () => g());
    z = smooth(z, smoothMs / 5);
    let m = 0;
    for (const v of z) m += v / z.length;
    let ss = 0;
    for (const v of z) ss += (v - m) ** 2 / z.length;
    const k = NOISE_SD / Math.sqrt(ss);
    return Float64Array.from(z, (v, i) => eff[i] + v * k);
  });
}

interface ExpResult {
  onset: number | null;
  offset: number | null;
}

function runOne(e: number, amp: number, n: number, smoothMs: number, thr: number) {
  const X = simulate(e, amp, n, smoothMs);
  const r = clusterPermTest1samp(X, {
    threshold: thr,
    adjacency: timeAdjacency(TIMES.length),
    nPermutations: N_PERM,
    seed: e,
  });
  let lo = Infinity;
  let hi = -Infinity;
  const sig: [number, number][] = [];
  r.clusters.forEach((c, i) => {
    if (r.pvals[i] > 0.05) return;
    sig.push([TIMES[c.idx[0]], TIMES[c.idx[c.idx.length - 1]]]);
    lo = Math.min(lo, c.idx[0]);
    hi = Math.max(hi, c.idx[c.idx.length - 1]);
  });
  return {
    r,
    sig,
    res: {
      onset: isFinite(lo) ? TIMES[lo] : null,
      offset: isFinite(hi) ? TIMES[hi] : null,
    } as ExpResult,
  };
}

export default function CPExtent() {
  const [amp, setAmp] = useState(1.5);
  const [n, setN] = useState(24);
  const [smoothKey, setSmoothKey] = useState<'0' | '10' | '20' | '40'>('20');
  const [pKey, setPKey] = useState<'0.05' | '0.01' | '0.001'>('0.05');
  const [exp, setExp] = useState(1);
  const [batch, setBatch] = useState<ExpResult[]>([]);
  const run = useRef(0);
  const keyD = useDebounced(`${amp}|${n}|${smoothKey}|${pKey}`, 300);
  const params = useMemo(() => {
    const [a, nn, sm, pp] = keyD.split('|').map(Number);
    return { amp: a, n: nn, smoothMs: sm, p: pp };
  }, [keyD]);
  const thr = useMemo(() => tThreshold(params.p, params.n - 1), [params]);

  const one = useMemo(() => runOne(exp - 1, params.amp, params.n, params.smoothMs, thr), [exp, params, thr]);

  useEffect(() => {
    const id = ++run.current;
    const out: ExpResult[] = [];
    setBatch([]);
    const step = () => {
      if (id !== run.current) return;
      const until = Math.min(N_EXP, out.length + 4);
      while (out.length < until) out.push(runOne(out.length, params.amp, params.n, params.smoothMs, thr).res);
      setBatch([...out]);
      if (out.length < N_EXP) setTimeout(step, 0);
    };
    setTimeout(step, 0);
    return () => {
      run.current++;
    };
  }, [params, thr]);

  const t = one.r.t;
  const det = batch.filter((b) => b.onset !== null) as {
    onset: number;
    offset: number;
  }[];
  const med = (a: number[]) => {
    if (!a.length) return NaN;
    const s = [...a].sort((x, y) => x - y);
    return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
  };
  const on = det.map((d) => d.onset * 1000);
  const off = det.map((d) => d.offset * 1000);
  const pct = (k: number) => (det.length ? `${Math.round((100 * k) / det.length)}%` : '–');
  const yMax = Math.max(4, ...Array.from(t, Math.abs)) * 1.05;
  return (
    <div>
      <div className="demo-controls">
        <Slider label="Effect amplitude (peak)" value={amp} min={0} max={3} step={0.25} unit="µV" onChange={setAmp} />
        <Slider label="Participants" value={n} min={10} max={60} step={2} onChange={setN} />
        <Segmented
          label="Noise smoothness"
          options={(['0', '10', '20', '40'] as const).map((v) => ({
            value: v,
            label: `${v} ms`,
          }))}
          value={smoothKey}
          onChange={setSmoothKey}
        />
        <Segmented
          label="Cluster-forming p"
          options={(['0.05', '0.01', '0.001'] as const).map((v) => ({
            value: v,
            label: v.replace('0.', '.'),
          }))}
          value={pKey}
          onChange={setPKey}
        />
        <Slider label="Experiment shown" value={exp} min={1} max={N_EXP} onChange={setExp} />
      </div>
      <LinePlot
        x={TIMES.map((v) => v * 1000)}
        xLabel="time (ms)"
        yLabel="t"
        yDomain={[-yMax, yMax]}
        height={240}
        series={[
          { y: Array.from(t), label: 't', color: 'var(--text)' },
          { y: TIMES.map(() => thr), color: 'var(--text-muted)', dashed: true },
          {
            y: TIMES.map(() => -thr),
            color: 'var(--text-muted)',
            dashed: true,
          },
          {
            y: effectShape(params.amp).map((v) => (v / NOISE_SD) * Math.sqrt(params.n)),
            label: 'expected t',
            color: 'var(--c-choose)',
            dashed: true,
          },
        ]}
        spans={[
          { x0: 300, x1: 500, color: 'var(--c-choose)' },
          ...one.sig.map(([a, b]) => ({
            x0: a * 1000 - 2.5,
            x1: b * 1000 + 2.5,
            color: 'var(--accent)',
          })),
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text)' }}>observed t</span>
        <span style={{ ['--sw' as string]: 'var(--c-choose)' }}>true effect (300–500 ms) and the t it would give without noise</span>
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>significant cluster (p ≤ .05)</span>
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>cluster-forming threshold ±{thr.toFixed(2)}</span>
      </div>
      <div className="demo-row" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem' }}>
        <div style={{ flex: '1 1 300px' }}>
          <NullHistogram
            values={on}
            xMin={0}
            xMax={800}
            bins={32}
            width={400}
            height={190}
            xLabel="onset of the significant cluster (ms)"
            yLabel="experiments"
            markers={[{ x: 300, label: 'true onset', color: 'var(--c-choose)' }]}
          />
        </div>
        <div style={{ flex: '1 1 300px' }}>
          <NullHistogram
            values={off}
            xMin={0}
            xMax={800}
            bins={32}
            width={400}
            height={190}
            xLabel="offset of the significant cluster (ms)"
            yLabel="experiments"
            markers={[{ x: 500, label: 'true offset', color: 'var(--c-choose)' }]}
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          significant cluster in <b>{det.length}</b> of {batch.length} experiments
        </span>
        <span>
          onset: median <b>{isNaN(med(on)) ? '–' : `${Math.round(med(on))} ms`}</b>, at or before 300 ms in <b>{pct(on.filter((v) => v <= 300 + 1e-6).length)}</b>
        </span>
        <span>
          offset: median <b>{isNaN(med(off)) ? '–' : `${Math.round(med(off))} ms`}</b>, at or after 500 ms in <b>{pct(off.filter((v) => v >= 500 - 1e-6).length)}</b>
        </span>
        <span>{batch.length < N_EXP ? `running… ${batch.length} of ${N_EXP}` : 'done'}</span>
      </div>
      <p className="demo-note">
        Simulated: {params.n} participants per experiment, one condition difference per participant at 200 Hz (0–800 ms): a smooth bump that is exactly zero outside 300–500 ms,
        plus noise with a standard deviation of {NOISE_SD} µV, smoothed in time to mimic the autocorrelation of real EEG. Each experiment gets its own cluster permutation test (
        {N_PERM} sign flips). Samples at 300 and 500 ms carry no effect, so a cluster that includes them reaches into time where the effect is zero.
      </p>
      <CodeBlock
        title="MNE-Python: the same simulation (NumPy’s random numbers, so it agrees in distribution)"
        code={cpExtentCode({
          amp: params.amp,
          nSubj: params.n,
          smooth: params.smoothMs,
          pThresh: params.p,
          nExp: N_EXP,
          nPerm: N_PERM,
        })}
      />
    </div>
  );
}
