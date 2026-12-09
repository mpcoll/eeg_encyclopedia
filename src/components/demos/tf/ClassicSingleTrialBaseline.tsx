/**
 * Simulated illustration of the problem studied by Grandchamp & Delorme (2011): a few noisy
 * trials with high power dominate the trial average, and dividing each trial by its own baseline
 * inflates power. Three ways to combine trials and baseline are compared. NOT the original data.
 */
import { useMemo, useState } from 'react';
import { baselineIndices } from '../../../lib/dsp/baseline';
import { forEachTrialPower, morletKernel } from '../../../lib/dsp/kernels';
import { frequencies } from '../../../lib/dsp/morlet';
import { gaussian, rng } from '../../../lib/dsp/random';
import { bandNoise, colouredNoise, timeVector } from '../../../lib/dsp/simulate';
import CodeBlock from '../CodeBlock';
import Heatmap from '../Heatmap';
import { SIMULATED_NOTE, singleTrialBaselineCode } from './code/baselines';
import { LinePlot, Segmented, Slider } from '../ui';

const SFREQ = 200;
const TIMES = timeVector(SFREQ, -1.5, 2);
const N = TIMES.length;
const N_TRIALS = 60;
const FREQS = frequencies(4, 45, 26, 'log');
const BANK = FREQS.map((f) => morletKernel(SFREQ, f, 5));
const BASELINE: [number, number] = [-0.7, -0.2];
const VIEW: [number, number] = [-0.8, 1.6];

type Method = 'classic' | 'single' | 'fullepoch';
const METHOD_LABEL: Record<Method, string> = {
  classic: 'Average, then baseline',
  single: 'Baseline each trial, then average',
  fullepoch: 'Normalize each trial by its whole epoch, then average and baseline',
};
const COLORS: Record<Method, string> = { classic: 'var(--accent)', single: 'var(--c-pitfall)', fullepoch: 'var(--c-choose)' };

const smoothstep = (x: number) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));

/** Clean trials (pink noise + alpha with a decrease after 0.2 s) and one artifact per trial. */
const SIM = (() => {
  const rand = rng(5);
  const randn = gaussian(rand);
  const env = Float64Array.from(TIMES, (t) => 1 - 0.55 * (smoothstep((t - 0.05) / 0.25) - smoothstep((t - 0.9) / 0.3)));
  const clean: Float64Array[] = [];
  const artifact: Float64Array[] = [];
  for (let tr = 0; tr < N_TRIALS; tr++) {
    const x = colouredNoise(N, 1, randn);
    const a = bandNoise(N, SFREQ, 8, 12, randn);
    for (let i = 0; i < N; i++) x[i] += 1.4 * a[i] * env[i];
    clean.push(x);
    // A burst of broadband (muscle-like) noise lasting ~0.5 s, somewhere after the stimulus.
    const c = 0.2 + 1.0 * rand();
    const w = bandNoise(N, SFREQ, 15, 90, randn);
    artifact.push(Float64Array.from(TIMES, (t, i) => 6 * w[i] * Math.exp(-(((t - c) / 0.2) ** 4))));
  }
  return { clean, artifact };
})();

function band(rows: Float64Array[], lo: number, hi: number): number[] {
  const ks = FREQS.map((f, k) => (f >= lo && f <= hi ? k : -1)).filter((k) => k >= 0);
  return Array.from(rows[0], (_, t) => ks.reduce((s, k) => s + rows[k][t], 0) / ks.length);
}

export default function ClassicSingleTrialBaseline() {
  const [nNoisy, setNNoisy] = useState(3);
  const [method, setMethod] = useState<Method>('classic');

  const res = useMemo(() => {
    // Spread the noisy trials over the session: trials 0, 20, 40, 1, 21, ...
    const noisy = new Set(Array.from({ length: nNoisy }, (_, k) => (k % 3) * 20 + Math.floor(k / 3)));
    const data = SIM.clean.map((x, tr) => (noisy.has(tr) ? x.map((v, i) => v + SIM.artifact[tr][i]) : x));
    const idx = baselineIndices(TIMES, BASELINE);
    const nF = FREQS.length;
    const acc = { classic: FREQS.map(() => new Float64Array(N)), single: FREQS.map(() => new Float64Array(N)), fullepoch: FREQS.map(() => new Float64Array(N)) };
    forEachTrialPower(data, BANK, (_, p) => {
      for (let f = 0; f < nF; f++) {
        const row = p[f];
        let base = 0;
        for (const i of idx) base += row[i];
        base /= idx.length;
        let whole = 0;
        for (let i = 0; i < N; i++) whole += row[i];
        whole /= N;
        for (let i = 0; i < N; i++) {
          acc.classic[f][i] += row[i];
          acc.single[f][i] += row[i] / base;
          acc.fullepoch[f][i] += row[i] / whole;
        }
      }
    });
    const toDb = (rows: Float64Array[], divideByBaseline: boolean) =>
      rows.map((row) => {
        let base = 1;
        if (divideByBaseline) {
          base = 0;
          for (const i of idx) base += row[i];
          base /= idx.length;
        } else base = data.length;
        return row.map((v) => 10 * Math.log10(v / base));
      });
    const maps: Record<Method, Float64Array[]> = {
      classic: toDb(acc.classic, true),
      single: toDb(acc.single, false),
      fullepoch: toDb(acc.fullepoch, true),
    };
    const i0 = TIMES.findIndex((t) => t >= VIEW[0]);
    const i1 = TIMES.findIndex((t) => t > VIEW[1]);
    const crop = (rows: Float64Array[]) => rows.map((r) => r.slice(i0, i1));
    const cropped = { classic: crop(maps.classic), single: crop(maps.single), fullepoch: crop(maps.fullepoch) };
    return {
      times: TIMES.slice(i0, i1),
      maps: cropped,
      alpha: (Object.keys(cropped) as Method[]).map((m) => ({ m, y: band(cropped[m], 8, 12) })),
      high: (Object.keys(cropped) as Method[]).map((m) => ({ m, y: band(cropped[m], 25, 45) })),
    };
  }, [nNoisy]);

  const t = Array.from(res.times);
  const zero = { y: t.map(() => 0), color: 'var(--text-muted)', dashed: true };
  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0, marginBottom: '0.6rem' }}>
        <Segmented<Method> label="Map shows" value={method} onChange={setMethod} options={(Object.keys(METHOD_LABEL) as Method[]).map((m) => ({ value: m, label: METHOD_LABEL[m] }))} />
      </div>
      <Heatmap data={res.maps[method]} times={res.times} freqs={FREQS} colormap="rdbu" vmin={-6} vmax={6} colorbarLabel="dB re. baseline" markers={[{ t: 0, label: 'stimulus' }]} height={270} />
      <Slider label="Noisy trials (out of 60)" value={nNoisy} min={0} max={6} onChange={setNNoisy} />
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">Alpha (8–12 Hz): a real decrease</div>
          <LinePlot x={t} series={[...res.alpha.map((s) => ({ y: s.y, color: COLORS[s.m] })), zero]} yDomain={[-8, 6]} xLabel="Time (s)" yLabel="dB" vlines={[{ x: 0 }]} height={200} width={420} />
        </div>
        <div>
          <div className="demo-panel-title">25–45 Hz: no real change</div>
          <LinePlot x={t} series={[...res.high.map((s) => ({ y: s.y, color: COLORS[s.m] })), zero]} yDomain={[-8, 6]} xLabel="Time (s)" yLabel="dB" vlines={[{ x: 0 }]} height={200} width={420} />
        </div>
      </div>
      <div className="demo-legend">
        {(Object.keys(METHOD_LABEL) as Method[]).map((m) => (
          <span key={m} style={{ ['--sw' as string]: COLORS[m] }}>{METHOD_LABEL[m]}</span>
        ))}
      </div>
      <div className="demo-readout">
        <span>Morlet wavelets, 5 cycles</span>
        <span>baseline <b>{BASELINE[0]} to {BASELINE[1]} s</b></span>
        <span>noisy trial: a 0.5 s burst of 15–90 Hz noise after the stimulus</span>
      </div>
      <CodeBlock code={singleTrialBaselineCode(method)} title="MNE-Python: the same analysis on your own epochs" note={SIMULATED_NOTE} />
    </div>
  );
}
