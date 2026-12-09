/** Slide a wavelet along a signal: the convolution output is large where the signal matches the wavelet. */
import { useMemo, useState } from 'react';
import { morlet } from '../../../lib/dsp/morlet';
import { simulateTrials } from '../../../lib/dsp/simulate';
import { tfrMorlet } from '../../../lib/dsp/tfr';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { convolutionCode } from './code/morlet';

const SFREQ = 250;
const { times, trials } = simulateTrials({
  sfreq: SFREQ,
  tmin: 0,
  tmax: 2,
  nTrials: 1,
  noise: 0.25,
  noiseExponent: 0,
  seed: 7,
  bursts: [
    { freq: 20, center: 0.45, fwhm: 0.25, amplitude: 1, phaseLocked: true },
    { freq: 8, center: 1.3, fwhm: 0.45, amplitude: 1, phaseLocked: true },
  ],
});
const signal = trials[0];
const tArr = Array.from(times);

export default function ConvolutionDemo() {
  const [freq, setFreq] = useState(8);
  const [n, setN] = useState(5);
  const [pos, setPos] = useState(0.7);

  const amp = useMemo(() => {
    const res = tfrMorlet([signal], { sfreq: SFREQ, freqs: [freq], nCycles: n, norm: 'amplitude' });
    return Array.from(res.power[0], Math.sqrt);
  }, [freq, n]);

  const wave = useMemo(() => {
    const w = morlet(SFREQ, freq, n, 'amplitude');
    const peak = Math.max(...w.envelope);
    return tArr.map((t) => {
      const dt = t - pos;
      const sd = w.sigmaT;
      if (Math.abs(dt) > 5 * sd) return NaN;
      return (Math.exp(-(dt * dt) / (2 * sd * sd)) / peak) * Math.cos(2 * Math.PI * freq * dt) * 1.2;
    });
  }, [freq, n, pos]);

  const idx = Math.round(pos * SFREQ);
  const sofar = amp.map((a, i) => (i <= idx ? a : NaN));

  return (
    <div>
      <LinePlot
        title="Signal and wavelet (real part)"
        x={tArr}
        series={[
          { y: Array.from(signal), color: 'var(--text-muted)' },
          { y: wave, color: 'var(--accent)' },
        ]}
        yDomain={[-2, 2]}
        height={190}
        vlines={[{ x: pos }]}
      />
      <LinePlot
        title={`Convolution output: amplitude at ${freq} Hz`}
        x={tArr}
        series={[
          { y: amp, color: 'var(--border)' },
          { y: sofar, color: 'var(--c-pitfall)' },
        ]}
        yDomain={[0, 1.3]}
        xLabel="Time (s)"
        yLabel="Amplitude"
        height={190}
        dots={[{ x: pos, y: amp[idx] }]}
      />
      <div className="demo-controls">
        <Slider label="Wavelet position" unit="s" min={0} max={2} step={0.01} value={pos} format={(v) => v.toFixed(2)} onChange={setPos} />
        <Slider label="Wavelet frequency" unit="Hz" min={4} max={30} step={1} value={freq} onChange={setFreq} />
        <Slider label="Cycles" min={2} max={12} step={0.5} value={n} onChange={setN} />
      </div>
      <div className="demo-readout">
        <span>amplitude at {pos.toFixed(2)} s = <b>{fmt(amp[idx], 2)}</b></span>
        <span>true bursts: <b>20 Hz</b> at 0.45 s, <b>8 Hz</b> at 1.3 s (amplitude 1)</span>
      </div>
      <CodeBlock code={convolutionCode(freq, n, pos)} />
    </div>
  );
}
