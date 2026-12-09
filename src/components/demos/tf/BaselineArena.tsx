/**
 * Baseline normalizations side by side on simulated data with known components:
 * an evoked theta response, an alpha decrease (optionally starting before the stimulus),
 * a gamma increase, and optional noisy trials.
 */
import { useEffect, useMemo, useState } from 'react';
import { baselineIndices, normalizeRow } from '../../../lib/dsp/baseline';
import { forEachTrialPower, morletKernel } from '../../../lib/dsp/kernels';
import { frequencies } from '../../../lib/dsp/morlet';
import { gaussian, rng } from '../../../lib/dsp/random';
import { bandNoise, colouredNoise, timeVector } from '../../../lib/dsp/simulate';
import CodeBlock from '../CodeBlock';
import Heatmap, { type Rect } from '../Heatmap';
import { SIMULATED_NOTE, baselineArenaCode } from './code/baselines';
import { Checkbox, Segmented, Slider, fmt } from '../ui';

const SFREQ = 200;
const TIMES = timeVector(SFREQ, -1.6, 2);
const N = TIMES.length;
const MAX_TRIALS = 80;
const FREQS = frequencies(3, 45, 26, 'log');
const BANK = FREQS.map((f) => morletKernel(SFREQ, f, 5));
const VIEW: [number, number] = [-1.1, 1.6];

type Win = 'early' | 'late' | 'touch' | 'long';
const WINDOWS: Record<Win, { label: string; win: [number, number] }> = {
  early: { label: '−1.0 to −0.6 s', win: [-1.0, -0.6] },
  late: { label: '−0.5 to −0.1 s', win: [-0.5, -0.1] },
  touch: { label: '−0.3 to 0 s', win: [-0.3, 0] },
  long: { label: '−1.0 to −0.1 s', win: [-1.0, -0.1] },
};
type Single = 'trial' | 'epoch';

const smoothstep = (x: number) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));

const PARTS = (() => {
  const rand = rng(31);
  const randn = gaussian(rand);
  const noise: Float64Array[] = [];
  const alpha: Float64Array[] = [];
  const gamma: Float64Array[] = [];
  const artifact: Float64Array[] = [];
  for (let tr = 0; tr < MAX_TRIALS; tr++) {
    noise.push(colouredNoise(N, 1, randn));
    alpha.push(bandNoise(N, SFREQ, 8.5, 11.5, randn));
    gamma.push(bandNoise(N, SFREQ, 32, 44, randn));
    const c = 0.2 + rand();
    const w = bandNoise(N, SFREQ, 15, 90, randn);
    artifact.push(Float64Array.from(TIMES, (t, i) => 6 * w[i] * Math.exp(-(((t - c) / 0.2) ** 4))));
  }
  const evoked = Float64Array.from(TIMES, (t) => 1.6 * Math.exp(-((t - 0.15) ** 2) / (2 * 0.09 ** 2)) * Math.cos(2 * Math.PI * 4 * (t - 0.15)));
  const gammaEnv = Float64Array.from(TIMES, (t) => 0.45 * (smoothstep((t - 0.05) / 0.1) - smoothstep((t - 0.4) / 0.1)));
  const ercEnv = (anticip: boolean) =>
    Float64Array.from(TIMES, (t) => {
      const drop = 0.5 * (smoothstep((t - 0.15) / 0.2) - smoothstep((t - 1.0) / 0.3));
      const pre = anticip ? 0.3 * (smoothstep((t + 0.6) / 0.5) - smoothstep((t - 0.15) / 0.2)) : 0;
      return 1.3 * (1 - drop - pre);
    });
  return { noise, alpha, gamma, artifact, evoked, gammaEnv, ercEnv };
})();

const PANELS = [
  { key: 'db', title: 'dB (average, then baseline)', mode: 'db' as const, lim: [-6, 6] as [number, number], unit: 'dB' },
  { key: 'percent', title: '% change (average, then baseline)', mode: 'percent' as const, lim: [-100, 100] as [number, number], unit: '%' },
  { key: 'zscore', title: 'z-score (average, then baseline)', mode: 'zscore' as const, lim: undefined, unit: 'z' },
  { key: 'single', title: '', mode: 'db' as const, lim: [-6, 6] as [number, number], unit: 'dB' },
];

const TRUTH: Rect[] = [
  { t0: 0.0, t1: 0.3, f0: 3, f1: 6, label: 'evoked θ' },
  { t0: 0.25, t1: 1.05, f0: 8.5, f1: 11.5, label: 'α ↓' },
  { t0: 0.05, t1: 0.45, f0: 32, f1: 44, label: 'γ ↑' },
];

function regionMean(rows: Float64Array[], times: ArrayLike<number>, t0: number, t1: number, f0: number, f1: number): number {
  let s = 0;
  let n = 0;
  FREQS.forEach((f, k) => {
    if (f < f0 || f > f1) return;
    for (let i = 0; i < times.length; i++) if (times[i] >= t0 && times[i] <= t1) (s += rows[k][i]), n++;
  });
  return s / n;
}

export default function BaselineArena() {
  const [win, setWin] = useState<Win>('late');
  const [anticip, setAnticip] = useState(false);
  const [noisy, setNoisy] = useState(false);
  const [nTrials, setNTrials] = useState(60);
  const [single, setSingle] = useState<Single>('trial');
  // Computed in the browser only: the readouts are sensitive to floating-point differences
  // between the server render and the client, which would break hydration.
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);

  // Single-trial power for the current data (kept, so that changing the baseline is fast).
  const trialPower = useMemo(() => {
    if (!ready) return [];
    const env = PARTS.ercEnv(anticip);
    const trials = Array.from({ length: nTrials }, (_, tr) => {
      const x = PARTS.noise[tr].slice();
      for (let i = 0; i < N; i++) x[i] += env[i] * PARTS.alpha[tr][i] + PARTS.gammaEnv[i] * PARTS.gamma[tr][i] + PARTS.evoked[i];
      if (noisy && tr % 20 === 7) for (let i = 0; i < N; i++) x[i] += PARTS.artifact[tr][i];
      return x;
    });
    const out: Float32Array[][] = [];
    forEachTrialPower(trials, BANK, (_, p) => out.push(p.map((r) => Float32Array.from(r))));
    return out;
  }, [anticip, noisy, nTrials, ready]);

  const res = useMemo(() => {
    if (!trialPower.length) return null;
    const w = WINDOWS[win].win;
    const idx = baselineIndices(TIMES, w);
    const nF = FREQS.length;
    const avg = FREQS.map(() => new Float64Array(N));
    const sing = FREQS.map(() => new Float64Array(N));
    for (const p of trialPower)
      for (let f = 0; f < nF; f++) {
        const row = p[f];
        let ref = 0;
        if (single === 'trial') for (const i of idx) ref += row[i];
        else for (let i = 0; i < N; i++) ref += row[i];
        ref /= single === 'trial' ? idx.length : N;
        for (let i = 0; i < N; i++) {
          avg[f][i] += row[i];
          sing[f][i] += row[i] / ref;
        }
      }
    const mean = (row: Float64Array) => idx.reduce((s, i) => s + row[i], 0) / idx.length;
    const i0 = TIMES.findIndex((t) => t >= VIEW[0]);
    const i1 = TIMES.findIndex((t) => t > VIEW[1]);
    const times = TIMES.slice(i0, i1);
    const maps = PANELS.map((panel) => {
      let rows: Float64Array[];
      if (panel.key === 'single')
        rows = single === 'trial' ? sing.map((r) => r.map((v) => 10 * Math.log10(v / trialPower.length))) : sing.map((r) => normalizeRow(r, mean(r), idx, 'db'));
      else rows = avg.map((r) => normalizeRow(r, mean(r), idx, panel.mode));
      const crop = rows.map((r) => r.slice(i0, i1));
      let lim = panel.lim;
      if (!lim) {
        const vals = crop.flatMap((r) => Array.from(r, Math.abs)).sort((a, b) => a - b);
        const q = vals[Math.floor(0.98 * (vals.length - 1))];
        lim = [-q, q];
      }
      return {
        crop,
        lim,
        alpha: regionMean(crop, times, 0.4, 0.9, 8.5, 11.5),
        theta: regionMean(crop, times, 0.05, 0.25, 3, 6),
        gamma: regionMean(crop, times, 0.1, 0.4, 32, 44),
      };
    });
    return { times, maps, w };
  }, [trialPower, win, single]);

  if (!res) return <p className="demo-readout">Computing…</p>;
  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0, marginBottom: '0.6rem' }}>
        <Segmented<Win> label="Baseline window" value={win} onChange={setWin} options={(Object.keys(WINDOWS) as Win[]).map((k) => ({ value: k, label: WINDOWS[k].label }))} />
      </div>
      <div className="demo-controls" style={{ marginTop: 0, marginBottom: '0.6rem' }}>
        <Checkbox label="Alpha starts to decrease before the stimulus (anticipation)" checked={anticip} onChange={setAnticip} />
        <Checkbox label="Add noisy trials (1 in 20)" checked={noisy} onChange={setNoisy} />
      </div>
      <div className="demo-pair">
        {PANELS.map((panel, k) => {
          const m = res.maps[k];
          return (
            <div key={panel.key}>
              {panel.key === 'single' ? (
                <div className="demo-panel-title" style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
                  dB, single-trial:
                  <Segmented<Single> value={single} onChange={setSingle} options={[{ value: 'trial', label: 'each trial ÷ its baseline' }, { value: 'epoch', label: 'each trial ÷ its whole epoch' }]} />
                </div>
              ) : (
                <div className="demo-panel-title">{panel.title}</div>
              )}
              <Heatmap
                data={m.crop}
                times={res.times}
                freqs={FREQS}
                colormap="rdbu"
                vmin={m.lim[0]}
                vmax={m.lim[1]}
                colorbarLabel={panel.unit}
                markers={[{ t: 0 }]}
                truth={[...TRUTH, { t0: res.w[0], t1: res.w[1], f0: 3, f1: 45 }]}
                height={250}
                width={420}
              />
              <div className="demo-readout" style={{ marginTop: 0 }}>
                <span>θ <b>{fmt(m.theta, 2)}</b></span>
                <span>α <b>{fmt(m.alpha, 2)}</b></span>
                <span>γ <b>{fmt(m.gamma, 2)}</b> {panel.unit}</span>
              </div>
            </div>
          );
        })}
      </div>
      <Slider label="Trials" value={nTrials} min={10} max={MAX_TRIALS} step={5} onChange={setNTrials} />
      <div className="demo-readout">
        <span>Morlet wavelets, 5 cycles (temporal FWHM 620 ms at 3 Hz, 41 ms at 45 Hz)</span>
        <span>readouts: mean inside each box</span>
      </div>
      <CodeBlock code={baselineArenaCode(WINDOWS[win].win, single, nTrials)} title="MNE-Python: the same analysis on your own epochs" note={SIMULATED_NOTE} />
    </div>
  );
}
