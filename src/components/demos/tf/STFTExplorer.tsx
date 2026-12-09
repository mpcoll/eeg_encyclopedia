/**
 * Spectrogram of one simulated trial with a chosen window shape and length, and the window's
 * frequency response on a decibel scale (side lobes = spectral leakage).
 */
import { useMemo, useState } from 'react';
import { kernelResolution, stftKernel, tfrKernels, type STFTWindow } from '../../../lib/dsp/kernels';
import { simulateTrials } from '../../../lib/dsp/simulate';
import Heatmap from '../Heatmap';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { stftExplorerCode } from './code/spectral';

const SFREQ = 250;
const FREQS = Array.from({ length: 49 }, (_, i) => 2 + i);
const SIM = simulateTrials({
  sfreq: SFREQ,
  tmin: 0,
  tmax: 3,
  nTrials: 1,
  noise: 0.01,
  noiseExponent: 0,
  seed: 3,
  bursts: [
    { freq: 10, center: 1.5, fwhm: 20, amplitude: 3 }, // strong, sustained
    { freq: 23, center: 1.5, fwhm: 20, amplitude: 0.1 }, // weak (−30 dB), sustained
    { freq: 40, center: 1.5, fwhm: 0.05, amplitude: 1.5 }, // brief burst
  ],
});
const VIEW: [number, number] = [0.5, 2.5];

export default function STFTExplorer() {
  const [win, setWin] = useState(0.4);
  const [shape, setShape] = useState<STFTWindow>('hann');

  const res = useMemo(() => {
    const bank = FREQS.map((f) => stftKernel(SFREQ, f, win, shape));
    const { power } = tfrKernels(SIM.trials, bank);
    const i0 = Math.round(VIEW[0] * SFREQ);
    const i1 = Math.round(VIEW[1] * SFREQ) + 1;
    let peak = 0;
    for (const r of power) for (let t = i0; t < i1; t++) peak = Math.max(peak, r[t]);
    const db = power.map((r) => Float64Array.from(r.slice(i0, i1), (v) => 10 * Math.log10(v / peak)));
    const kr = kernelResolution(stftKernel(SFREQ, 25, win, shape), SFREQ);
    const rp = Math.max(...kr.response);
    const x: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < kr.f.length; i += 2) {
      const d = kr.f[i] - 25;
      if (d >= -20 && d <= 20) {
        x.push(d);
        y.push(Math.max(-90, 20 * Math.log10(kr.response[i] / rp + 1e-12)));
      }
    }
    return { db, times: SIM.times.slice(i0, i1), kr, x, y };
  }, [win, shape]);

  return (
    <div>
      <Heatmap
        data={res.db}
        times={res.times}
        freqs={FREQS}
        vmin={-50}
        vmax={0}
        colorbarLabel="Power (dB re. peak)"
        hlines={[{ f: 10, label: '10 Hz (strong)' }, { f: 23, label: '23 Hz (−30 dB)' }]}
        markers={[{ t: 1.5, label: '40 Hz burst' }]}
        height={270}
      />
      <div className="demo-controls">
        <Segmented<STFTWindow>
          label="Window shape"
          value={shape}
          onChange={setShape}
          options={[
            { value: 'rect', label: 'Rectangular' },
            { value: 'hann', label: 'Hann' },
            { value: 'gaussian', label: 'Gaussian' },
          ]}
        />
        <Slider label="Window length" min={0.1} max={1} step={0.05} value={win} format={(v) => `${fmt(v * 1000, 0)} ms`} onChange={setWin} />
      </div>
      <LinePlot
        title="Window frequency response (leakage)"
        x={res.x}
        series={[{ y: res.y, color: 'var(--c-pitfall)' }]}
        yDomain={[-90, 3]}
        xLabel="Distance from the analysed frequency (Hz)"
        yLabel="dB"
        height={190}
        vlines={[{ x: -13, label: '10 Hz seen from 23 Hz' }]}
      />
      <div className="demo-readout">
        <span>temporal FWHM <b>{fmt(res.kr.fwhmTime * 1000, 0)} ms</b></span>
        <span>spectral FWHM <b>{fmt(res.kr.fwhmFreq, 1)} Hz</b></span>
      </div>
      <CodeBlock code={stftExplorerCode(win, shape)} note="Applied to the first trial of your own epochs (the demo's trial is simulated). MNE has no STFT time-frequency function, so SciPy computes the spectrogram." />
    </div>
  );
}
