/**
 * Simulated illustration of Kalcher & Pfurtscheller (1995): band power computed from single
 * trials ("instantaneous band power") includes the evoked potential, which can mask an ERD;
 * the inter-trial variance (power after removing the average response) does not.
 * NOT the original data.
 */
import { useEffect, useMemo, useState } from 'react';
import { average } from '../../../lib/dsp/baseline';
import { convolveComplex, hilbertKernel } from '../../../lib/dsp/kernels';
import { gaussian, rng } from '../../../lib/dsp/random';
import { bandNoise, colouredNoise, timeVector } from '../../../lib/dsp/simulate';
import { LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { intertrialVarianceCode } from './code/phaseInduced';

const SFREQ = 128;
const TIMES = timeVector(SFREQ, -2, 3);
const N = TIMES.length;
const N_TRIALS = 80;
const REF: [number, number] = [-1.5, -0.5];
const VIEW: [number, number] = [-1.5, 2.5];
const KERNEL = hilbertKernel(SFREQ, 10, 4).kernels[0]; // 8-12 Hz band

const smoothstep = (x: number) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));

const BASE = (() => {
  const rand = rng(8);
  const randn = gaussian(rand);
  // Alpha amplitude drops to 50% from ~0.2 s to 1.5 s (a 75% power decrease).
  const env = Float64Array.from(TIMES, (t) => 1 - 0.5 * (smoothstep(t / 0.3) - smoothstep((t - 1.4) / 0.4)));
  return Array.from({ length: N_TRIALS }, () => {
    const x = colouredNoise(N, 1, randn);
    const a = bandNoise(N, SFREQ, 8.5, 11.5, randn);
    for (let i = 0; i < N; i++) x[i] = 0.5 * x[i] + 1.5 * env[i] * a[i];
    return x;
  });
})();

/** A visual evoked potential with energy in the alpha band (a damped ~10 Hz wave). */
const VEP = Float64Array.from(TIMES, (t) => Math.exp(-((t - 0.2) ** 2) / (2 * 0.08 ** 2)) * Math.cos(2 * Math.PI * 9.5 * (t - 0.2)));

export default function ClassicIntertrialVariance() {
  const [vep, setVep] = useState(3);
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);

  const res = useMemo(() => {
    if (!ready) return null;
    const trials = BASE.map((x) => x.map((v, i) => v + vep * VEP[i]));
    const z = trials.map((x) => convolveComplex(x, KERNEL));
    const mRe = new Float64Array(N);
    const mIm = new Float64Array(N);
    for (const c of z) for (let i = 0; i < N; i++) (mRe[i] += c.re[i] / N_TRIALS), (mIm[i] += c.im[i] / N_TRIALS);
    const bp = new Float64Array(N);
    const itv = new Float64Array(N);
    for (const c of z)
      for (let i = 0; i < N; i++) {
        bp[i] += c.re[i] ** 2 + c.im[i] ** 2;
        itv[i] += (c.re[i] - mRe[i]) ** 2 + (c.im[i] - mIm[i]) ** 2;
      }
    const i0 = TIMES.findIndex((t) => t >= VIEW[0]);
    const i1 = TIMES.findIndex((t) => t > VIEW[1]);
    const pct = (p: Float64Array) => {
      let r = 0;
      let n = 0;
      TIMES.forEach((t, i) => t >= REF[0] && t <= REF[1] && ((r += p[i]), n++));
      r /= n;
      return Array.from(p.slice(i0, i1), (v) => (100 * (v - r)) / r);
    };
    return { times: Array.from(TIMES.slice(i0, i1)), erp: Array.from(average(trials).slice(i0, i1)), bp: pct(bp), itv: pct(itv) };
  }, [vep, ready]);

  if (!res) return <p className="demo-readout">Computing…</p>;
  const zero = res.times.map(() => 0);
  return (
    <div>
      <LinePlot title="Average of the trials (ERP)" x={res.times} series={[{ y: res.erp, color: 'var(--text)' }]} yDomain={[-3.5, 3.5]} xLabel="Time (s)" yLabel="Amplitude" vlines={[{ x: 0, label: 'stimulus' }]} height={170} />
      <LinePlot
        title="8–12 Hz power, % change from the reference period"
        x={res.times}
        series={[{ y: res.bp, color: 'var(--accent)' }, { y: res.itv, color: 'var(--c-pitfall)' }, { y: zero, color: 'var(--text-muted)', dashed: true }]}
        yDomain={[-100, 150]}
        xLabel="Time (s)"
        yLabel="% change"
        vlines={[{ x: 0 }]}
        spans={[{ x0: REF[0], x1: REF[1], color: 'var(--text-muted)', label: 'reference' }]}
        height={230}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>band power (square each trial, then average)</span>
        <span style={{ ['--sw' as string]: 'var(--c-pitfall)' }}>inter-trial variance (remove the average first)</span>
      </div>
      <Slider label="Size of the evoked potential" value={vep} min={0} max={4} step={0.5} onChange={setVep} />
      <div className="demo-readout">
        <span><b>{N_TRIALS}</b> simulated trials</span>
        <span>the alpha rhythm loses 75% of its power from about 0.3 to 1.4 s</span>
      </div>
      <CodeBlock code={intertrialVarianceCode()} title="MNE-Python: the same analysis on your own data" note="The demo's trials are simulated; the code applies the same steps to an mne.Epochs object." />
    </div>
  );
}
