/**
 * Simulated illustration of the pattern reported by Hoogenboom et al. (2006): sustained visually
 * induced gamma-band activity, accompanied by alpha/beta decreases, analysed with Morlet wavelets
 * or multitapers on a modest number of trials. NOT the original data.
 */
import { useMemo, useState } from 'react';
import { applyBaseline } from '../../../lib/dsp/baseline';
import { morletKernel, multitaperKernels, tfrKernels } from '../../../lib/dsp/kernels';
import { frequencies } from '../../../lib/dsp/morlet';
import { gaussian, rng } from '../../../lib/dsp/random';
import { bandNoise, colouredNoise, timeVector } from '../../../lib/dsp/simulate';
import Heatmap from '../Heatmap';
import { Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { sustainedGammaCode } from './code/spectral';

const SFREQ = 300;
const TMIN = -1;
const TMAX = 2.6;
const FREQS = frequencies(5, 100, 40, 'log');
const BASELINE: [number, number] = [-0.6, -0.2];
const VIEW: [number, number] = [-0.6, 2.2];
const MAX_TRIALS = 40;

const smooth = (t: number, a: number, b: number, r = 0.1) =>
  1 / (1 + Math.exp(-(t - a) / (r / 4))) - 1 / (1 + Math.exp(-(t - b) / (r / 4)));

const DATA = (() => {
  const times = timeVector(SFREQ, TMIN, TMAX);
  const randn = gaussian(rng(9));
  const rand = rng(10);
  const trials = Array.from({ length: MAX_TRIALS }, () => {
    const bg = colouredNoise(times.length, 1, randn);
    const gamma = bandNoise(times.length, SFREQ, 55, 75, randn);
    const alpha = bandNoise(times.length, SFREQ, 9, 12, randn);
    const beta = bandNoise(times.length, SFREQ, 16, 24, randn);
    const lag = 0.05 * rand();
    return Float64Array.from(times, (t, i) => {
      const on = smooth(t, 0.15 + lag, 2.0 + lag, 0.15);
      return 1.0 * bg[i] + 0.2 * (0.15 + on) * gamma[i] + 0.9 * (1 - 0.5 * on) * alpha[i] + 0.4 * (1 - 0.4 * on) * beta[i];
    });
  });
  return { times, trials };
})();

type Method = 'morlet' | 'multitaper';

export default function ClassicSustainedGamma() {
  const [method, setMethod] = useState<Method>('multitaper');
  const [nTrials, setNTrials] = useState(10);

  const res = useMemo(() => {
    const bank =
      method === 'morlet'
        ? FREQS.map((f) => morletKernel(SFREQ, f, 7))
        : FREQS.map((f) => (f < 30 ? morletKernel(SFREQ, f, 7) : multitaperKernels(SFREQ, f, f * 0.4, 8)));
    const { power } = tfrKernels(DATA.trials.slice(0, nTrials), bank);
    const db = applyBaseline(power, DATA.times, BASELINE, 'db');
    const i0 = DATA.times.findIndex((t) => t >= VIEW[0]);
    const i1 = DATA.times.findIndex((t) => t > VIEW[1]);
    return { map: db.map((r) => r.slice(i0, i1)), times: DATA.times.slice(i0, i1) };
  }, [method, nTrials]);

  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0, marginBottom: '0.6rem' }}>
        <Segmented<Method>
          label="Analysis"
          value={method}
          onChange={setMethod}
          options={[
            { value: 'morlet', label: 'Morlet, 7 cycles' },
            { value: 'multitaper', label: 'Multitaper above 30 Hz' },
          ]}
        />
        <Slider label="Trials" min={3} max={MAX_TRIALS} step={1} value={nTrials} onChange={setNTrials} />
      </div>
      <Heatmap
        data={res.map}
        times={res.times}
        freqs={FREQS}
        colormap="rdbu"
        vmin={-6}
        vmax={6}
        colorbarLabel="Power change (dB)"
        markers={[{ t: 0, label: 'stimulus on' }, { t: 2, label: 'off' }]}
        truth={[{ t0: 0.15, t1: 2.0, f0: 55, f1: 75, label: 'gamma' }]}
        height={280}
      />
      <CodeBlock code={sustainedGammaCode(method, nTrials)} title="MNE-Python: the same analysis on your own data" note="The demo's trials are simulated." />
    </div>
  );
}
