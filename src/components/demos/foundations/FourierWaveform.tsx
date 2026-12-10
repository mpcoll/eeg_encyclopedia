/**
 * Waveform shape, harmonics and phase: a non-sinusoidal 10 Hz rhythm has power at 20, 30, 40 Hz…
 * Randomizing the phases keeps the amplitude spectrum but destroys the waveform; keeping only the
 * fundamental leaves a sinusoid.
 */
import { useEffect, useMemo, useState } from 'react';
import { ampPhase, fromAmpPhase } from '../../../lib/dsp/fourier';
import { rng } from '../../../lib/dsp/random';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { Stems } from './fourierPlots';
import { waveformCode, type PhaseMode, type Shape } from './code/fourier';

const SFREQ = 400;
const F0 = 10;
const KMAX = 19; // harmonics up to 190 Hz, below the 200 Hz Nyquist frequency
const FMAX = 100;
const FLOOR = -50;
const SHOW = 0.3; // s shown

function harmonics(shape: Shape): { amps: number[]; phases: number[] } {
  const k = Array.from({ length: KMAX }, (_, i) => i + 1);
  if (shape === 'arch') return { amps: k.map((j) => 3 / (4 * j * j - 1)), phases: k.map(() => 0) };
  if (shape === 'sawtooth') return { amps: k.map((j) => 1 / j), phases: k.map(() => Math.PI / 2) };
  return { amps: k.map((j) => (j % 2 ? 1 / j : 0)), phases: k.map(() => -Math.PI / 2) };
}

export default function FourierWaveform() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [shape, setShape] = useState<Shape>('arch');
  const [s, setS] = useState(1);
  const [mode, setMode] = useState<PhaseMode>('original');
  const [seed, setSeed] = useState(1);

  const res = useMemo(() => {
    if (!ready) return null;
    const n = SFREQ; // 1 s: bins every 1 Hz, every harmonic on a bin
    const t = Array.from({ length: n }, (_, i) => i / SFREQ);
    const h = harmonics(shape);
    const amps = h.amps.map((a, i) => (i === 0 ? a : a * s));
    const build = (a: number[], ph: number[]) => t.map((tt) => a.reduce((acc, ak, i) => acc + ak * Math.cos(2 * Math.PI * (i + 1) * F0 * tt + ph[i]), 0));
    const original = build(amps, h.phases);
    let x: number[];
    if (mode === 'fundamental') x = build([amps[0]], [h.phases[0]]);
    else if (mode === 'random') {
      // Same amplitude spectrum, random phases at every bin.
      const sp = ampPhase(original, SFREQ);
      const r = rng(seed);
      const ph = Array.from(sp.phase, (p, k) => (k === 0 || k === n / 2 ? p : (r() * 2 - 1) * Math.PI));
      x = Array.from(fromAmpPhase(sp.amp, ph, n));
    } else x = original;
    const sp = ampPhase(x, SFREQ);
    const ref = sp.amp[F0];
    const idx = Array.from(sp.freqs.keys()).filter((k) => sp.freqs[k] >= 1 && sp.freqs[k] <= FMAX);
    const f = idx.map((k) => sp.freqs[k]);
    const db = idx.map((k) => (sp.amp[k] > 1e-9 ? Math.max(20 * Math.log10(sp.amp[k] / ref), FLOOR) : NaN));
    let pAll = 0;
    for (let k = 1; k < sp.amp.length; k++) pAll += sp.amp[k] ** 2;
    const share = 1 - sp.amp[F0] ** 2 / pAll;
    const h2 = sp.amp[2 * F0] / ref;
    const h3 = sp.amp[3 * F0] / ref;
    return { t, x, original, f, db, share, h2, h3 };
  }, [ready, shape, s, mode, seed]);

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented
          label="Waveform"
          options={[
            { value: 'arch', label: 'Arch (mu-like)' },
            { value: 'sawtooth', label: 'Sawtooth' },
            { value: 'square', label: 'Square' },
          ]}
          value={shape}
          onChange={setShape}
        />
        <Slider label="Non-sinusoidality" value={s} min={0} max={1} step={0.05} format={(v) => v.toFixed(2)} onChange={setS} />
      </div>
      <div className="demo-controls">
        <Segmented
          label="Phases"
          options={[
            { value: 'original', label: 'Original' },
            { value: 'random', label: 'Randomized' },
            { value: 'fundamental', label: 'Fundamental only' },
          ]}
          value={mode}
          onChange={setMode}
        />
        {mode === 'random' && (
          <div style={{ alignSelf: 'end' }}>
            <button type="button" className="demo-button" onClick={() => setSeed((v) => v + 1)}>
              New random phases
            </button>
          </div>
        )}
      </div>
    </>
  );
  const code = <CodeBlock code={waveformCode({ shape, s, mode }, SFREQ, F0, KMAX)} />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const m = Math.round(SHOW * SFREQ);
  const tt = res.t.slice(0, m);
  const lim = Math.max(2, Math.ceil(Math.max(...res.x.map(Math.abs), ...res.original.map(Math.abs)) * 2) / 2);
  const harmonicLines = [2, 3, 4].map((j) => ({ x: j * F0, label: `${j}f`, color: 'var(--border)' }));
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Waveform ({F0} Hz rhythm, first {SHOW * 1000} ms)</div>
          <LinePlot
            x={tt}
            width={400}
            height={220}
            yDomain={[-lim, lim]}
            xLabel="Time (s)"
            series={[
              ...(mode !== 'original' ? [{ y: res.original.slice(0, m), color: 'var(--border)' }] : []),
              { y: res.x.slice(0, m), color: 'var(--accent)' },
            ]}
          />
          {mode !== 'original' && (
            <div className="demo-legend">
              <span style={{ ['--sw' as string]: 'var(--accent)' }}>{mode === 'random' ? 'randomized phases' : 'fundamental only'}</span>
              <span style={{ ['--sw' as string]: 'var(--border)' }}>original</span>
            </div>
          )}
        </div>
        <div>
          <div className="demo-panel-title">Amplitude spectrum</div>
          <Stems x={res.f} y={res.db} base={FLOOR} xDomain={[0, FMAX]} yDomain={[FLOOR, 5]} xLabel="Frequency (Hz)" yLabel="dB re the 10 Hz component" height={220} vlines={harmonicLines} />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          20 Hz (2nd harmonic): <b>{res.h2 > 1e-6 ? `${fmt(20 * Math.log10(res.h2), 2)} dB` : 'none'}</b>
        </span>
        <span>
          30 Hz (3rd harmonic): <b>{res.h3 > 1e-6 ? `${fmt(20 * Math.log10(res.h3), 2)} dB` : 'none'}</b>
        </span>
        <span>
          power outside 10 Hz: <b>{(100 * res.share).toFixed(1)}%</b>
        </span>
      </div>
      <p className="demo-note">
        Each waveform is built from a {F0} Hz cosine and its harmonics (up to {KMAX * F0} Hz); the slider scales the harmonics. 1 s at {SFREQ} Hz, so every
        harmonic falls on a bin.
      </p>
      {code}
    </div>
  );
}
