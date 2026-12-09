/** Build a Morlet wavelet: see its shape in time and its frequency response, and the trade-off between them. */
import { useMemo, useState } from 'react';
import { fwhmFreq, fwhmTime, morlet, morletResponse, sigmaT } from '../../../lib/dsp/morlet';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { waveletExplorerCode } from './code/morlet';

const SFREQ = 1000;
const T_HALF = 0.6;

export default function WaveletExplorer() {
  const [freq, setFreq] = useState(10);
  const [n, setN] = useState(7);

  const time = useMemo(() => {
    const w = morlet(SFREQ, freq, n, 'amplitude');
    // Display version: peak-normalized (envelope max = 1), clipped to ±T_HALF.
    const x: number[] = [];
    const re: number[] = [];
    const im: number[] = [];
    const env: number[] = [];
    const envNeg: number[] = [];
    for (let k = 0; k < w.t.length; k++) {
      if (Math.abs(w.t[k]) > T_HALF) continue;
      const g = w.envelope[k];
      x.push(w.t[k]);
      re.push(g * Math.cos(2 * Math.PI * freq * w.t[k]));
      im.push(g * Math.sin(2 * Math.PI * freq * w.t[k]));
      env.push(g);
      envNeg.push(-g);
    }
    // Pad with zeros so the axis always spans ±T_HALF.
    if (x[0] > -T_HALF) {
      x.unshift(-T_HALF, x[0] - 1 / SFREQ);
      [re, im, env, envNeg].forEach((a) => a.unshift(0, 0));
    }
    if (x[x.length - 1] < T_HALF) {
      x.push(x[x.length - 1] + 1 / SFREQ, T_HALF);
      [re, im, env, envNeg].forEach((a) => a.push(0, 0));
    }
    return { x, re, im, env, envNeg };
  }, [freq, n]);

  const spectrum = useMemo(() => {
    const f = Array.from({ length: 401 }, (_, i) => (i / 400) * 80);
    return { f, g: f.map((fi) => morletResponse(freq, n, fi)) };
  }, [freq, n]);

  const ft = fwhmTime(freq, n);
  const ff = fwhmFreq(freq, n);

  return (
    <div>
      <div className="demo-row">
        <LinePlot
          title="In time"
          x={time.x}
          series={[
            { y: time.re, label: 'real' },
            { y: time.im, label: 'imaginary', color: 'var(--c-choose)', dashed: true },
            { y: time.env, color: 'var(--text-muted)' },
            { y: time.envNeg, color: 'var(--text-muted)' },
          ]}
          xDomain={[-T_HALF, T_HALF]}
          yDomain={[-1.1, 1.1]}
          xLabel="Time (s)"
          spans={[{ x0: -ft / 2, x1: ft / 2, label: `FWHM ${fmt(ft * 1000, 2)} ms` }]}
          height={260}
          width={400}
        />
        <LinePlot
          title="In frequency"
          x={spectrum.f}
          series={[{ y: spectrum.g, label: 'gain' }]}
          yDomain={[0, 1.1]}
          xLabel="Frequency (Hz)"
          spans={[{ x0: freq - ff / 2, x1: freq + ff / 2, label: `FWHM ${fmt(ff, 2)} Hz` }]}
          vlines={[{ x: freq }]}
          height={260}
          width={400}
        />
      </div>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--accent)' }}>real part</span>
        <span style={{ ['--sw' as string]: 'var(--c-choose)' }}>imaginary part</span>
        <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>Gaussian envelope</span>
      </div>
      <div className="demo-controls">
        <Slider label="Peak frequency" unit="Hz" min={2} max={60} step={1} value={freq} onChange={setFreq} />
        <Slider label="Number of cycles" min={2} max={15} step={0.5} value={n} onChange={setN} />
      </div>
      <div className="demo-readout">
        <span>σ<sub>t</sub> = <b>{fmt(sigmaT(freq, n) * 1000, 2)} ms</b></span>
        <span>temporal FWHM = <b>{fmt(ft * 1000, 2)} ms</b></span>
        <span>spectral FWHM = <b>{fmt(ff, 2)} Hz</b></span>
        <span>FWHM<sub>t</sub> × FWHM<sub>f</sub> = <b>{(ft * ff).toFixed(3)}</b> (never changes)</span>
      </div>
      <CodeBlock code={waveletExplorerCode(freq, n)} />
    </div>
  );
}
