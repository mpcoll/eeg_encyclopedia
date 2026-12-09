/**
 * Why time-frequency analysis? Simulated trials containing an evoked response (phase-locked),
 * an alpha decrease and a gamma burst (both with random phase). Four views of the same data:
 * one trial, the ERP, the power spectrum of the whole epoch, and the time-frequency map.
 */
import { useMemo, useState } from 'react';
import { applyBaseline, average } from '../../../lib/dsp/baseline';
import { fft, nextPow2 } from '../../../lib/dsp/fft';
import { morletKernel, tfrKernels } from '../../../lib/dsp/kernels';
import { frequencies } from '../../../lib/dsp/morlet';
import { gaussian, rng } from '../../../lib/dsp/random';
import { bandNoise, colouredNoise, timeVector } from '../../../lib/dsp/simulate';
import Heatmap from '../Heatmap';
import { Checkbox, LinePlot, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { whyTFCode } from './code/phaseInduced';

const SFREQ = 250;
const TIMES = timeVector(SFREQ, -0.8, 1.6);
const N = TIMES.length;
const MAX_TRIALS = 60;
const FREQS = frequencies(3, 60, 36, 'log');
const BASELINE: [number, number] = [-0.5, -0.15];
const VIEW: [number, number] = [-0.5, 1.4];

type Part = 'evoked' | 'alpha' | 'gamma';

const smoothstep = (x: number) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));

/** Components simulated once; the demo adds up the ones that are switched on. */
const PARTS = (() => {
  const rand = rng(11);
  const randn = gaussian(rand);
  const noise: Float64Array[] = [];
  const alpha: Float64Array[] = [];
  const gamma: Float64Array[] = [];
  const evoked: Float64Array[] = [];
  // Alpha amplitude: 1 before the stimulus, down to 0.5 between ~0.3 and 1.0 s.
  const env = Float64Array.from(TIMES, (t) => 1 - 0.5 * (smoothstep((t - 0.1) / 0.25) - smoothstep((t - 0.9) / 0.3)));
  for (let tr = 0; tr < MAX_TRIALS; tr++) {
    noise.push(colouredNoise(N, 1, randn));
    const a = bandNoise(N, SFREQ, 8.5, 11.5, randn);
    alpha.push(a.map((v, i) => 1.3 * v * env[i]));
    const phase = rand() * 2 * Math.PI;
    const c = 0.5 + 0.04 * randn();
    gamma.push(Float64Array.from(TIMES, (t) => 0.7 * Math.exp(-((t - c) ** 2) / (2 * 0.1 ** 2)) * Math.cos(2 * Math.PI * 40 * t + phase)));
    // Evoked response: the same waveform (a damped 5 Hz deflection) on every trial.
    evoked.push(Float64Array.from(TIMES, (t) => 2.2 * Math.exp(-((t - 0.2) ** 2) / (2 * 0.075 ** 2)) * Math.cos(2 * Math.PI * 5 * (t - 0.15))));
  }
  return { noise, alpha, gamma, evoked };
})();

const BANK = FREQS.map((f) => morletKernel(SFREQ, f, 7));

function spectrum(trials: Float64Array[]): { f: number[]; p: number[] } {
  const nfft = nextPow2(N);
  const win = Float64Array.from({ length: N }, (_, i) => Math.sin((Math.PI * (i + 0.5)) / N) ** 2);
  const acc = new Float64Array(nfft / 2 + 1);
  for (const x of trials) {
    const re = new Float64Array(nfft);
    const im = new Float64Array(nfft);
    for (let i = 0; i < N; i++) re[i] = x[i] * win[i];
    fft(re, im);
    for (let k = 0; k <= nfft / 2; k++) acc[k] += re[k] ** 2 + im[k] ** 2;
  }
  const f: number[] = [];
  const p: number[] = [];
  for (let k = 1; k <= nfft / 2; k++) {
    const fk = (k * SFREQ) / nfft;
    if (fk > 60) break;
    f.push(fk);
    p.push(10 * Math.log10(acc[k] / trials.length));
  }
  return { f, p };
}

export default function WhyTFDemo() {
  const [on, setOn] = useState<Record<Part, boolean>>({ evoked: true, alpha: true, gamma: true });
  const [nTrials, setNTrials] = useState(40);

  const res = useMemo(() => {
    const trials = Array.from({ length: nTrials }, (_, tr) => {
      const x = PARTS.noise[tr].slice();
      for (const part of ['evoked', 'alpha', 'gamma'] as Part[]) if (on[part]) for (let i = 0; i < N; i++) x[i] += PARTS[part][tr][i];
      return x;
    });
    const erp = average(trials);
    const { power } = tfrKernels(trials, BANK);
    const db = applyBaseline(power, TIMES, BASELINE, 'db');
    const i0 = TIMES.findIndex((t) => t >= VIEW[0]);
    const i1 = TIMES.findIndex((t) => t > VIEW[1]);
    return {
      trial: Array.from(trials[0].slice(i0, i1)),
      erp: Array.from(erp.slice(i0, i1)),
      times: TIMES.slice(i0, i1),
      map: db.map((r) => r.slice(i0, i1)),
      spec: spectrum(trials),
    };
  }, [on, nTrials]);

  const t = Array.from(res.times);
  const toggle = (p: Part) => (v: boolean) => setOn({ ...on, [p]: v });
  const stim = [{ x: 0, label: 'stimulus' }];

  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0, marginBottom: '0.6rem' }}>
        <Checkbox label="Evoked response (phase-locked)" checked={on.evoked} onChange={toggle('evoked')} />
        <Checkbox label="Alpha decrease (random phase)" checked={on.alpha} onChange={toggle('alpha')} />
        <Checkbox label="40 Hz burst (random phase)" checked={on.gamma} onChange={toggle('gamma')} />
      </div>
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">1. One trial</div>
          <LinePlot x={t} series={[{ y: res.trial }]} yDomain={[-6, 6]} xLabel="Time (s)" yLabel="Amplitude" vlines={stim} height={200} width={420} />
        </div>
        <div>
          <div className="demo-panel-title">2. Average of {nTrials} trials (the ERP)</div>
          <LinePlot x={t} series={[{ y: res.erp }]} yDomain={[-3, 3]} xLabel="Time (s)" yLabel="Amplitude" vlines={stim} height={200} width={420} />
        </div>
        <div>
          <div className="demo-panel-title">3. Power spectrum of the whole epoch</div>
          <LinePlot x={res.spec.f} series={[{ y: res.spec.p, color: 'var(--c-choose)' }]} xLabel="Frequency (Hz)" yLabel="Power (dB)" height={250} width={420} />
        </div>
        <div>
          <div className="demo-panel-title">4. Time-frequency power (average of single-trial maps)</div>
          <Heatmap data={res.map} times={res.times} freqs={FREQS} colormap="rdbu" vmin={-6} vmax={6} colorbarLabel="dB re. baseline" markers={[{ t: 0 }]} height={250} width={420} />
        </div>
      </div>
      <Slider label="Trials" value={nTrials} min={1} max={MAX_TRIALS} onChange={setNTrials} />
      <div className="demo-readout">
        <span>Morlet wavelets, 7 cycles</span>
        <span>baseline <b>{BASELINE[0]} to {BASELINE[1]} s</b></span>
      </div>
      <CodeBlock code={whyTFCode({ nTrials })} title="MNE-Python: the same analysis on your own data" note="The demo's trials are simulated; the code applies the same steps to an mne.Epochs object." />
    </div>
  );
}
