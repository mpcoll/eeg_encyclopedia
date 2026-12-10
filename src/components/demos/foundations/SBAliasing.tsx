/**
 * Sampling and aliasing: a sinusoid of frequency f sampled at fs. Above the Nyquist frequency the
 * samples are exactly those of a lower-frequency sinusoid (the alias), drawn dashed through them.
 * Right: the folding diagram, apparent frequency against true frequency.
 */
import { useEffect, useMemo, useState } from 'react';
import { signedAlias } from '../../../lib/dsp/sampling';
import { Checkbox, LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { aliasCode } from './code/signalBasics';

const FS_OPTIONS = [20, 50, 100, 250];
const F_MAX = 150;
const T_SHOW = 0.5;

export default function SBAliasing() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [fsIdx, setFsIdx] = useState(1);
  const [f, setF] = useState(40);
  const [showAlias, setShowAlias] = useState(true);
  const fs = FS_OPTIONS[fsIdx];
  const nyq = fs / 2;
  const fa = signedAlias(f, fs);
  const aliased = f > nyq + 1e-9;

  const data = useMemo(() => {
    if (!ready) return null;
    const nFine = 2000;
    const t = Array.from({ length: nFine + 1 }, (_, i) => (i / nFine) * T_SHOW);
    const cont = t.map((v) => Math.sin(2 * Math.PI * f * v));
    const alias = t.map((v) => Math.sin(2 * Math.PI * fa * v));
    const nS = Math.floor(T_SHOW * fs + 1e-9) + 1;
    const samples = Array.from({ length: nS }, (_, n) => ({ x: n / fs, y: Math.sin(2 * Math.PI * f * (n / fs)) }));
    // Folding diagram: apparent frequency for every true frequency.
    const fx = Array.from({ length: 601 }, (_, i) => (i / 600) * F_MAX);
    const fold = fx.map((v) => Math.abs(signedAlias(v, fs)));
    return { t, cont, alias, samples, fx, fold };
  }, [ready, f, fa, fs]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Sampling rate" value={fsIdx} min={0} max={FS_OPTIONS.length - 1} step={1} format={(i) => `${FS_OPTIONS[i]} Hz`} onChange={setFsIdx} />
      <Slider label="Signal frequency" value={f} min={0} max={F_MAX} step={0.5} format={(v) => v.toFixed(1)} unit="Hz" onChange={setF} />
      <Checkbox label="Draw the lowest-frequency sinusoid through the samples" checked={showAlias} onChange={setShowAlias} />
    </div>
  );
  const code = <CodeBlock code={aliasCode({ f, fs })} />;
  if (!data)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const A = 'var(--accent)';
  const P = 'var(--c-pitfall)';
  const series = [{ y: data.cont, color: 'var(--text-muted)' }];
  if (showAlias) series.push({ y: data.alias, color: P, dashed: true } as (typeof series)[number]);
  const nyqLines = [] as { x: number; label?: string; color?: string }[];
  for (let m = 1; m * nyq <= F_MAX + 1e-9; m++)
    nyqLines.push({ x: m * nyq, label: m === 1 ? 'fs/2' : m % 2 === 0 && m * nyq < F_MAX - 10 ? `${m / 2}·fs` : undefined, color: 'var(--text-muted)' });

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">The signal and its samples</div>
          <LinePlot
            x={data.t}
            series={series}
            dots={data.samples.map((d) => ({ ...d, color: A }))}
            xLabel="Time (s)"
            yDomain={[-1.2, 1.2]}
            height={240}
            width={400}
          />
        </div>
        <div>
          <div className="demo-panel-title">Where each frequency ends up</div>
          <LinePlot
            x={data.fx}
            series={[{ y: data.fold, color: A }]}
            dots={[{ x: f, y: Math.abs(fa), color: P }]}
            vlines={nyqLines}
            spans={[{ x0: nyq, x1: F_MAX, color: 'var(--c-pitfall)' }]}
            xLabel="True frequency (Hz)"
            yLabel="Apparent (Hz)"
            yDomain={[0, nyq * 1.08]}
            height={240}
            width={400}
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          Nyquist frequency <b>{fmt(nyq, 3)}</b> Hz
        </span>
        <span>
          samples per cycle <b>{f > 0 ? fmt(fs / f, 3) : '∞'}</b>
        </span>
        <span>
          apparent frequency <b>{fmt(Math.abs(fa), 3)}</b> Hz
        </span>
      </div>
      <p className="demo-note">
        {f === 0
          ? 'A constant signal.'
          : aliased
            ? `${fmt(f, 3)} Hz is above the Nyquist frequency: its samples are exactly those of a ${fmt(Math.abs(fa), 3)} Hz sinusoid${fa < 0 ? ' with its phase reversed' : ''}. After sampling, nothing can tell the two apart.`
            : Math.abs(f - nyq) < 1e-9
              ? 'Exactly at the Nyquist frequency there are two samples per cycle, and their values depend on the phase: here every sample falls on a zero crossing and the sinusoid vanishes.'
              : `${fmt(f, 3)} Hz is below the Nyquist frequency: the samples represent it faithfully.`}{' '}
        Shaded: frequencies above the Nyquist frequency, which fold back into 0 to {fmt(nyq, 3)} Hz.
      </p>
      {code}
    </div>
  );
}
