/**
 * Additive synthesis: build a signal from three sinusoids (frequency, amplitude, phase) and read
 * them back from its Fourier transform (amplitude and phase spectra).
 */
import { useEffect, useMemo, useState } from 'react';
import { ampPhase } from '../../../lib/dsp/fourier';
import { Checkbox, LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { Stems } from './fourierPlots';
import { synthesisCode, type Component } from './code/fourier';

const SFREQ = 200;
const DUR = 1;
const FMAX = 40;
const COLORS = ['var(--accent)', 'var(--c-pitfall)', 'var(--c-decide)'];

type Preset = 'rhythms' | 'square';
const PRESETS: Record<Preset, Component[]> = {
  rhythms: [
    { f: 6, a: 0.8, ph: 0 },
    { f: 10, a: 1, ph: 90 },
    { f: 23, a: 0.4, ph: 0 },
  ],
  // sin θ + sin 3θ / 3 + sin 5θ / 5: the first three terms of a square wave
  square: [
    { f: 5, a: 1, ph: -90 },
    { f: 15, a: 1 / 3, ph: -90 },
    { f: 25, a: 0.2, ph: -90 },
  ],
};

export default function FourierSynthesis() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [preset, setPreset] = useState<Preset>('rhythms');
  const [comps, setComps] = useState<Component[]>(PRESETS.rhythms);
  const [showParts, setShowParts] = useState(true);

  const choose = (p: Preset) => {
    setPreset(p);
    setComps(PRESETS[p]);
  };
  const update = (i: number, key: keyof Component, v: number) => setComps((cs) => cs.map((c, j) => (j === i ? { ...c, [key]: v } : c)));

  const res = useMemo(() => {
    if (!ready) return null;
    const n = SFREQ * DUR;
    const t = Array.from({ length: n }, (_, i) => i / SFREQ);
    const parts = comps.map((c) => t.map((s) => c.a * Math.cos(2 * Math.PI * c.f * s + (c.ph * Math.PI) / 180)));
    const sum = t.map((_, i) => parts.reduce((acc, p) => acc + p[i], 0));
    const { freqs, amp, phase } = ampPhase(sum, SFREQ);
    const idx = Array.from(freqs.keys()).filter((k) => freqs[k] <= FMAX);
    const f = idx.map((k) => freqs[k]);
    const a = idx.map((k) => amp[k]);
    // Phase is only meaningful where there is amplitude.
    const p = idx.map((k) => (amp[k] > 1e-3 ? (phase[k] * 180) / Math.PI : NaN));
    const present = idx.filter((k) => amp[k] > 1e-3).map((k) => ({ f: freqs[k], a: amp[k], ph: (phase[k] * 180) / Math.PI }));
    return { t, parts, sum, f, a, p, present };
  }, [ready, comps]);

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented
          label="Start from"
          options={[
            { value: 'rhythms', label: 'Three rhythms' },
            { value: 'square', label: 'Square-wave terms' },
          ]}
          value={preset}
          onChange={choose}
        />
        <div style={{ alignSelf: 'end' }}>
          <Checkbox label="Show the components" checked={showParts} onChange={setShowParts} />
        </div>
      </div>
      <div className="demo-controls">
        {comps.map((c, i) => (
          <div key={i}>
            <div className="demo-sub" style={{ color: COLORS[i] }}>Component {i + 1}</div>
            <Slider label="Frequency" value={c.f} min={1} max={FMAX} step={1} unit="Hz" onChange={(v) => update(i, 'f', v)} />
            <Slider label="Amplitude" value={c.a} min={0} max={1.5} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => update(i, 'a', v)} />
            <Slider label="Phase" value={c.ph} min={-180} max={180} step={15} format={(v) => `${v}°`} onChange={(v) => update(i, 'ph', v)} />
          </div>
        ))}
      </div>
    </>
  );
  const code = <CodeBlock code={synthesisCode(comps, SFREQ, DUR)} />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const peak = Math.max(...res.sum.map(Math.abs), 1);
  const lim = Math.ceil(peak * 2) / 2;
  const series = [
    ...(showParts ? res.parts.map((y, i) => ({ y, color: COLORS[i], dashed: true })) : []),
    { y: res.sum, color: 'var(--text)' },
  ];
  return (
    <div>
      {controls}
      <div style={{ marginTop: '0.8rem' }}>
        <div className="demo-panel-title">The signal: the sum of the components</div>
        <LinePlot x={res.t} series={series} xLabel="Time (s)" yLabel="Amplitude" yDomain={[-lim, lim]} height={200} />
        <div className="demo-legend">
          <span style={{ ['--sw' as string]: 'var(--text)' }}>sum</span>
          {showParts && comps.map((c, i) => <span key={i} style={{ ['--sw' as string]: COLORS[i] }}>{`${c.f} Hz`}</span>)}
        </div>
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Amplitude spectrum (Fourier transform of the sum)</div>
          <Stems x={res.f} y={res.a} base={0} xDomain={[0, FMAX]} yDomain={[0, Math.max(1.6, ...res.a)]} xLabel="Frequency (Hz)" yLabel="Amplitude" />
        </div>
        <div>
          <div className="demo-panel-title">Phase spectrum</div>
          <Stems x={res.f} y={res.p} base={0} xDomain={[0, FMAX]} yDomain={[-180, 180]} xLabel="Frequency (Hz)" yLabel="Phase (°)" color="var(--c-math)" dotsAtBase />
        </div>
      </div>
      <div className="demo-readout">
        <span>Read back from the transform:</span>
        {res.present.map((c) => (
          <span key={c.f}>
            <b>{fmt(c.f, 2)} Hz</b>: amplitude <b>{c.a.toFixed(2)}</b>, phase <b>{Math.round(c.ph)}°</b>
          </span>
        ))}
      </div>
      <p className="demo-note">
        {SFREQ} Hz, {DUR} s: frequency bins every 1/T = {fmt(1 / DUR, 2)} Hz. Each component is A·cos(2π f t + φ), so phase is measured relative to a cosine
        that peaks at t = 0. The spectra show only the transform of the sum: the components are recovered from it.
      </p>
      {code}
    </div>
  );
}
