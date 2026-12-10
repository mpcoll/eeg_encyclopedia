/**
 * Dawson's two techniques, simulated: superimposing many sweeps on one photograph (1947), where the
 * time-locked response shows as a darker band, and summing them (1951, 1954), where it emerges as a
 * waveform while the background cancels.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Slider, fmt, linearScale, niceTicks } from '../ui';
import CodeBlock from '../CodeBlock';
import { argExtreme, erpWaveform, mean, noiseTrials, rmsDiff, times, type ErpComponent } from './erAvgSim';
import { dawsonCode } from './code/erpAveraging';

const SFREQ = 1000;
const T = times(SFREQ, -0.02, 0.1);
const RESPONSE: ErpComponent[] = [
  { latency: 0.028, amplitude: 3, sd: 0.004 },
  { latency: 0.045, amplitude: -2, sd: 0.008 },
];
const SIGNAL = erpWaveform(T, RESPONSE);
const NOISE_UV = 15;
const MAX = 200;
const YLIM = 50;

function Superimposed({ sweeps }: { sweeps: Float64Array[] }) {
  const W = 400;
  const H = 220;
  const m = { top: 12, right: 14, bottom: 42, left: 56 };
  const sx = linearScale([T[0], T[T.length - 1]], [m.left, W - m.right]);
  const sy0 = linearScale([-YLIM, YLIM], [H - m.bottom, m.top]);
  const sy = (v: number) => Math.max(m.top, Math.min(H - m.bottom, sy0(v)));
  // Each sweep is faint; where many overlap (the time-locked part) the trace gets darker.
  const opacity = Math.max(0.06, Math.min(0.9, 2.5 / sweeps.length));
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="superimposed sweeps">
      {niceTicks(-YLIM, YLIM, 4).map((v) => (
        <g key={`y${v}`}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">{v}</text>
        </g>
      ))}
      {niceTicks(T[0] * 1000, T[T.length - 1] * 1000, 6).map((v) => (
        <text key={`x${v}`} x={sx(v / 1000)} y={H - m.bottom + 16} className="tick" textAnchor="middle">{v}</text>
      ))}
      <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
      {sweeps.map((s, k) => (
        <path
          key={k}
          fill="none"
          stroke="var(--text)"
          strokeOpacity={opacity}
          strokeWidth={1.2}
          d={Array.from(s, (v, i) => `${i ? 'L' : 'M'}${sx(T[i]).toFixed(1)},${sy(v).toFixed(1)}`).join('')}
        />
      ))}
      <line x1={sx(0)} x2={sx(0)} y1={m.top} y2={H - m.bottom} stroke="var(--text-muted)" strokeDasharray="3 3" />
      <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">Time after the stimulus (ms)</text>
      <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">µV</text>
    </svg>
  );
}

export default function ERAvgClassicDawson() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [n, setN] = useState(50);

  const sweeps = useMemo(() => (ready ? noiseTrials(MAX, T.length, NOISE_UV, 5, 1.5).map((x) => x.map((v, i) => v + SIGNAL[i])) : null), [ready]);
  const res = useMemo(() => {
    if (!sweeps) return null;
    const avg = mean(sweeps, n);
    const i0 = T.findIndex((t) => t >= 0.015);
    const i1 = T.findIndex((t) => t >= 0.04);
    return { avg, resid: rmsDiff(avg, SIGNAL), peakT: T[argExtreme(avg, i0, i1)] };
  }, [sweeps, n]);

  const controls = (
    <div className="demo-controls">
      <Slider label="Number of sweeps" value={n} min={1} max={MAX} step={1} onChange={setN} />
    </div>
  );
  const code = <CodeBlock code={dawsonCode({ nSweeps: n })} title="MNE-Python equivalent of the current settings" />;
  if (!res || !sweeps)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const A = 'var(--accent)';
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <div className="demo-panel-title">Superimposed: {n} sweep{n > 1 ? 's' : ''} on one photograph</div>
          <Superimposed sweeps={sweeps.slice(0, n)} />
        </div>
        <div>
          <div className="demo-panel-title">Summed and divided by {n}: the average</div>
          <LinePlot
            x={T.map((t) => t * 1000)}
            width={400}
            height={220}
            xLabel="Time after the stimulus (ms)"
            yLabel="µV"
            yDomain={n < 10 ? [-YLIM, YLIM] : [-8, 8]}
            vlines={[{ x: 0, color: 'var(--text-muted)' }]}
            series={[
              { y: Array.from(SIGNAL), color: 'var(--text)', dashed: true },
              { y: Array.from(res.avg), color: A },
            ]}
          />
        </div>
      </div>
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: 'var(--text)' }}>simulated response (dashed)</span>
        <span style={{ ['--sw' as string]: A }}>average</span>
      </div>
      <div className="demo-readout">
        <span>
          residual noise <b>{fmt(res.resid, 2)}</b> µV for a 3 µV response
        </span>
        <span>
          largest positive deflection 15–40 ms at <b>{Math.round(res.peakT * 1000)}</b> ms
        </span>
      </div>
      <p className="demo-note">
        Simulated, not Dawson’s recordings: a response of 3 µV peaking 28 ms after the stimulus, followed by a smaller negative wave, in background EEG of{' '}
        {NOISE_UV} µV RMS with most of its power at low frequencies, sampled at 1 kHz. The y-axis of the average narrows once 10 sweeps are summed.
      </p>
      {code}
    </div>
  );
}
