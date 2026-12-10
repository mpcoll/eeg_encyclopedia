/**
 * The sampling theorem: a signal containing no frequencies above B is fully determined by samples
 * taken faster than 2B per second, and the Whittaker–Shannon (sinc) interpolation recovers it between
 * the samples. Below 2B the reconstruction is a different, aliased signal.
 */
import { useEffect, useMemo, useState } from 'react';
import { rms, sincReconstruct } from '../../../lib/dsp/sampling';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { SINC_AMPS, SINC_PHASES, SINC_REL_FREQS, sincCode } from './code/signalBasics';

const T0 = -15;
const T1 = 16;
const NT = 400;

export default function SBReconstruct() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [B, setB] = useState(10);
  const [fs, setFs] = useState(25);

  const res = useMemo(() => {
    if (!ready) return null;
    const freqs = SINC_REL_FREQS.map((r) => r * B);
    const sig = (t: number) => freqs.reduce((s, f, i) => s + SINC_AMPS[i] * Math.sin(2 * Math.PI * f * t + SINC_PHASES[i]), 0);
    const nS = Math.floor((T1 - T0) * fs);
    const xs = Float64Array.from({ length: nS }, (_, n) => sig(T0 + n / fs));
    const t = Array.from({ length: NT }, (_, j) => j / (NT - 1));
    const truth = t.map(sig);
    const recon = Array.from(sincReconstruct(xs, T0, fs, t));
    const err = rms(recon.map((v, j) => v - truth[j])) / rms(truth);
    const dots: { x: number; y: number }[] = [];
    for (let n = 0; n < nS; n++) {
      const tn = T0 + n / fs;
      if (tn >= -1e-9 && tn <= 1 + 1e-9) dots.push({ x: tn, y: xs[n] });
    }
    return { t, truth, recon, err, dots };
  }, [ready, B, fs]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Highest frequency in the signal, B" value={B} min={4} max={20} step={1} unit="Hz" onChange={setB} />
      <Slider label="Sampling rate" value={fs} min={5} max={60} step={1} unit="Hz" onChange={setFs} />
    </div>
  );
  const code = <CodeBlock code={sincCode({ B, fs })} />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const ok = fs > 2 * B;
  return (
    <div>
      {controls}
      <LinePlot
        x={res.t}
        series={[
          { y: res.truth, color: 'var(--text-muted)' },
          { y: res.recon, color: ok ? 'var(--accent)' : 'var(--c-pitfall)', dashed: true },
        ]}
        dots={res.dots.map((d) => ({ ...d, color: ok ? 'var(--accent)' : 'var(--c-pitfall)' }))}
        xLabel="Time (s)"
        yDomain={[-3, 3]}
        height={260}
      />
      <div className="demo-readout">
        <span>
          Nyquist rate 2B <b>{2 * B}</b> Hz
        </span>
        <span>
          sampling rate <b>{fs}</b> Hz ({fs > 2 * B ? 'above' : fs === 2 * B ? 'equal to' : 'below'} 2B)
        </span>
        <span>
          reconstruction error <b>{fmt(100 * res.err, 2)}%</b> RMS
        </span>
      </div>
      <p className="demo-note">
        Grey: a signal made of six sinusoids between {fmt(0.2 * B, 2)} and {B} Hz. Dots: its samples. Dashed: the signal rebuilt from the samples alone, by placing a sinc
        function on every sample (samples from −15 to 16 s; one second shown).
      </p>
      {code}
    </div>
  );
}
