/**
 * The time-frequency uncertainty principle: a Gaussian-windowed oscillation cannot be both brief
 * and narrow-band. Top: the kernel and its spectrum at one frequency. Bottom: how the two common
 * choices (fixed duration vs fixed number of cycles) tile the time-frequency plane.
 */
import { useMemo, useState } from 'react';
import { LinePlot, Segmented, Slider, fmt, linearScale, niceTicks } from '../ui';
import CodeBlock from '../CodeBlock';
import { uncertaintyCode } from './code/phaseInduced';

type Mode = 'duration' | 'cycles';
const K = 2 * Math.sqrt(2 * Math.LN2); // FWHM / SD of a Gaussian
const PRODUCT = (K * K) / (2 * Math.PI); // FWHM_t · FWHM_f for a Gaussian window ≈ 0.883

const TMAX = 2;
const FMAX = 60;

export default function UncertaintyDemo() {
  const [mode, setMode] = useState<Mode>('cycles');
  const [dur, setDur] = useState(0.3); // FWHM in time (s), fixed-duration mode
  const [cycles, setCycles] = useState(6);
  const [freq, setFreq] = useState(10);

  const fwhmT = (f: number) => (mode === 'duration' ? dur : (K * cycles) / (2 * Math.PI * f));
  const fwhmF = (f: number) => PRODUCT / fwhmT(f);

  const kernel = useMemo(() => {
    const ft = fwhmT(freq);
    const sd = ft / K;
    const t = Array.from({ length: 401 }, (_, i) => -0.6 + (1.2 * i) / 400);
    const env = t.map((x) => Math.exp(-(x * x) / (2 * sd * sd)));
    const re = t.map((x, i) => env[i] * Math.cos(2 * Math.PI * freq * x));
    const sdf = fwhmF(freq) / K;
    const f = Array.from({ length: 301 }, (_, i) => (FMAX * i) / 300);
    const resp = f.map((x) => Math.exp(-((x - freq) ** 2) / (2 * sdf * sdf)));
    return { t, env, re, f, resp, ft, ff: fwhmF(freq) };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, dur, cycles, freq]);

  const tiles = useMemo(() => {
    const out: { t0: number; t1: number; f0: number; f1: number; row: number; hit: boolean }[] = [];
    let f = mode === 'duration' ? fwhmF(1) / 2 : 2;
    let row = 0;
    while (f - fwhmF(f) / 2 < FMAX && row < 60) {
      const df = fwhmF(f);
      const dt = fwhmT(f);
      const hit = Math.abs(f - freq) <= df / 2;
      for (let t0 = 0, col = 0; t0 < TMAX - 1e-9; t0 += dt, col++)
        out.push({ t0, t1: Math.min(TMAX, t0 + dt), f0: Math.max(0, f - df / 2), f1: Math.min(FMAX, f + df / 2), row: row + col, hit: hit && col === Math.floor(1 / dt) });
      // Next centre: tiles touch at their half-maximum edges.
      if (mode === 'duration') f += df;
      else {
        const half = K / cycles / 2; // fwhmF(f) = (K / cycles) · f
        f = (f * (1 + half)) / (1 - half);
      }
      row++;
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, dur, cycles, freq]);

  const W = 640;
  const H = 260;
  const m = { top: 10, right: 14, bottom: 40, left: 52 };
  const sx = linearScale([0, TMAX], [m.left, W - m.right]);
  const sy = linearScale([0, FMAX], [H - m.bottom, m.top]);

  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0, marginBottom: '0.6rem' }}>
        <Segmented<Mode>
          label="Window"
          value={mode}
          onChange={setMode}
          options={[
            { value: 'duration', label: 'Fixed duration (Gabor / STFT)' },
            { value: 'cycles', label: 'Fixed number of cycles (wavelet)' },
          ]}
        />
      </div>
      <div className="demo-controls" style={{ marginTop: 0 }}>
        {mode === 'duration' ? (
          <Slider label="Window FWHM" value={dur} min={0.05} max={1} step={0.01} unit="s" onChange={setDur} />
        ) : (
          <Slider label="Cycles" value={cycles} min={2} max={15} step={0.5} onChange={setCycles} />
        )}
        <Slider label="Frequency" value={freq} min={3} max={50} step={1} unit="Hz" onChange={setFreq} />
      </div>
      <div className="demo-pair">
        <div>
          <div className="demo-panel-title">Kernel at {freq} Hz (time)</div>
          <LinePlot
            x={kernel.t}
            series={[{ y: kernel.re, color: 'var(--accent)' }, { y: kernel.env, color: 'var(--text-muted)', dashed: true }]}
            spans={[{ x0: -kernel.ft / 2, x1: kernel.ft / 2, label: `${fmt(kernel.ft * 1000, 2)} ms` }]}
            yDomain={[-1.05, 1.05]}
            xLabel="Time (s)"
            height={190}
            width={420}
          />
        </div>
        <div>
          <div className="demo-panel-title">Its frequency response</div>
          <LinePlot
            x={kernel.f}
            series={[{ y: kernel.resp, color: 'var(--c-choose)' }]}
            spans={[{ x0: freq - kernel.ff / 2, x1: freq + kernel.ff / 2, label: `${fmt(kernel.ff, 2)} Hz`, color: 'var(--c-choose)' }]}
            yDomain={[0, 1.05]}
            xLabel="Frequency (Hz)"
            height={190}
            width={420}
          />
        </div>
      </div>
      <div className="demo-panel-title" style={{ marginTop: '0.6rem' }}>How the windows tile the time-frequency plane (one tile = time FWHM × frequency FWHM)</div>
      <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Time-frequency tiling">
        {tiles.map((r, i) => (
          <rect
            key={i}
            x={sx(r.t0)}
            y={sy(r.f1)}
            width={Math.max(0, sx(r.t1) - sx(r.t0))}
            height={Math.max(0, sy(r.f0) - sy(r.f1))}
            fill={r.hit ? 'var(--c-pitfall)' : 'var(--accent)'}
            fillOpacity={r.hit ? 0.55 : r.row % 2 ? 0.1 : 0.22}
            stroke="var(--bg-elev)"
            strokeWidth={0.8}
          />
        ))}
        {niceTicks(0, FMAX, 6).map((v) => (
          <text key={`f${v}`} x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">{v}</text>
        ))}
        {niceTicks(0, TMAX, 5).map((v) => (
          <text key={`t${v}`} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">{v}</text>
        ))}
        <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">Time (s)</text>
        <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">Frequency (Hz)</text>
      </svg>
      <div className="demo-readout">
        <span>time FWHM <b>{fmt(kernel.ft * 1000, 2)} ms</b></span>
        <span>frequency FWHM <b>{fmt(kernel.ff, 2)} Hz</b></span>
        <span>product <b>{fmt(kernel.ft * kernel.ff, 2)}</b> (the same for every Gaussian window: halve the duration and the bandwidth doubles)</span>
      </div>
      <CodeBlock code={uncertaintyCode({ mode, dur, cycles, freq })} title="MNE-Python: the resolution of these settings" />
    </div>
  );
}
