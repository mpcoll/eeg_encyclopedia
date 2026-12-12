/**
 * Why EEG sees synchronous populations: N sources, a fraction p of them in phase (a shared 10 Hz rhythm),
 * the rest with random phases and frequencies. In-phase sources add their amplitudes (∝ pN); the others add
 * like a random walk (∝ √((1−p)N)).
 */
import { useEffect, useMemo, useState } from 'react';
import { rng } from '../../../lib/dsp/random';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { synchronyCode } from './code/neuralOrigins';

const FRACS = [0, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]; // %
const SFREQ = 250;
const DUR = 1;
const K = 300; // sinusoids used to synthesize the asynchronous sum (same statistics as many more)

const big = (n: number) => (n >= 1e6 ? `${fmt(n / 1e6, 2)} million` : Math.round(n).toLocaleString('en-US'));

function LogLog(props: { n: number; p: number }) {
  const { n, p } = props;
  const W = 400;
  const H = 260;
  const m = { top: 14, right: 12, bottom: 42, left: 56 };
  const x0 = 1;
  const x1 = 7;
  const y0 = 0;
  const y1 = 7;
  const sx = (lx: number) => m.left + ((lx - x0) / (x1 - x0)) * (W - m.left - m.right);
  const sy = (ly: number) => H - m.bottom - ((ly - y0) / (y1 - y0)) * (H - m.top - m.bottom);
  const xs = Array.from({ length: 121 }, (_, i) => x0 + (i / 120) * (x1 - x0));
  const path = (f: (lx: number) => number) => {
    let d = '';
    let pen = false;
    for (const lx of xs) {
      const ly = f(lx);
      if (!Number.isFinite(ly) || ly < y0) {
        pen = false;
        continue;
      }
      d += `${pen ? 'L' : 'M'}${sx(lx).toFixed(1)},${sy(Math.min(ly, y1)).toFixed(1)}`;
      pen = true;
    }
    return d;
  };
  const syncL = (lx: number) => Math.log10((p / 100) * 10 ** lx);
  const asyncL = (lx: number) => 0.5 * Math.log10((1 - p / 100) * 10 ** lx);
  const ln = Math.log10(n);
  const pow = (e: number) => (e === 0 ? '1' : e === 1 ? '10' : `10${'⁰¹²³⁴⁵⁶⁷'[e]}`);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Amplitude of the summed signal vs number of sources">
      {[0, 1, 2, 3, 4, 5, 6, 7].map((e) => (
        <g key={`y${e}`}>
          <line x1={m.left} x2={W - m.right} y1={sy(e)} y2={sy(e)} className="grid" />
          <text x={m.left - 6} y={sy(e) + 4} className="tick" textAnchor="end">{pow(e)}</text>
        </g>
      ))}
      {[1, 2, 3, 4, 5, 6, 7].map((e) => (
        <text key={`x${e}`} x={sx(e)} y={H - m.bottom + 16} className="tick" textAnchor="middle">{pow(e)}</text>
      ))}
      <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
      <path d={path((lx) => lx)} fill="none" stroke="var(--text-muted)" strokeDasharray="4 4" />
      <text x={sx(5.2)} y={sy(5.2) - 6} className="tick">all in phase (N)</text>
      <path d={path((lx) => lx / 2)} fill="none" stroke="var(--text-muted)" strokeDasharray="4 4" />
      <text x={sx(6.1)} y={sy(3.05) + 14} className="tick">none (√N)</text>
      {p > 0 && <path d={path(syncL)} fill="none" stroke="var(--accent)" strokeWidth={2} />}
      {p < 100 && <path d={path(asyncL)} fill="none" stroke="var(--c-pitfall)" strokeWidth={2} />}
      <line x1={sx(ln)} x2={sx(ln)} y1={m.top} y2={H - m.bottom} stroke="var(--text-muted)" strokeDasharray="2 3" />
      {p > 0 && syncL(ln) >= y0 && <circle cx={sx(ln)} cy={sy(syncL(ln))} r={4.5} fill="var(--accent)" stroke="var(--bg-elev)" strokeWidth={1.5} />}
      {p < 100 && <circle cx={sx(ln)} cy={sy(asyncL(ln))} r={4.5} fill="var(--c-pitfall)" stroke="var(--bg-elev)" strokeWidth={1.5} />}
      <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">Number of sources N</text>
      <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">Amplitude (one source = 1)</text>
    </svg>
  );
}

export default function NOSynchrony() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [logN, setLogN] = useState(6);
  const [fIdx, setFIdx] = useState(4);
  const n = Math.round(10 ** logN);
  const p = FRACS[fIdx];
  const nSync = Math.round((p / 100) * n);
  const nAsync = n - nSync;
  const ampSync = nSync;
  const ampAsync = Math.sqrt(nAsync);

  const sig = useMemo(() => {
    if (!ready) return null;
    const nT = SFREQ * DUR;
    const t = Array.from({ length: nT }, (_, i) => i / SFREQ);
    // Asynchronous sources: random phases and frequencies (2-40 Hz). The sum of many such sinusoids is
    // Gaussian noise; K components scaled by sqrt(nAsync / K) have the same variance as nAsync of them.
    const r = rng(7);
    const comps = Array.from({ length: K }, () => ({ f: 2 + 38 * r(), ph: 2 * Math.PI * r() }));
    const unit = t.map((ti) => comps.reduce((s, c) => s + Math.sin(2 * Math.PI * c.f * ti + c.ph), 0) / Math.sqrt(K));
    return { t, unit };
  }, [ready]);

  const asyncTrace = sig ? sig.unit.map((v) => v * ampAsync) : [];
  const syncTrace = sig ? sig.t.map((ti) => ampSync * Math.sin(2 * Math.PI * 10 * ti)) : [];
  const sum = asyncTrace.map((v, i) => v + syncTrace[i]);
  const lim = Math.max(1, ...sum.map(Math.abs)) * 1.1;
  // Plot in thousands or millions of single-source amplitudes, so the tick labels stay short.
  const yScale = lim >= 1e6 ? 1e6 : lim >= 1e4 ? 1e3 : 1;
  const scaled = (y: number[]) => (yScale === 1 ? y : y.map((v) => v / yScale));
  const yLabel = yScale === 1 ? 'Amplitude (one source = 1)' : `Amplitude (× ${yScale === 1e6 ? '1 million' : '1000'})`;
  const cross = p > 0 && p < 100 ? (1 - p / 100) / (p / 100) ** 2 : NaN;

  return (
    <div>
      <div className="demo-controls">
        <Slider label="Number of sources N" value={logN} min={1} max={7} step={0.5} format={(v) => big(10 ** v)} onChange={setLogN} />
        <Slider label="Fraction in phase" value={fIdx} min={0} max={FRACS.length - 1} step={1} format={(i) => `${FRACS[i]}%`} onChange={setFIdx} />
      </div>
      {sig ? (
        <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
          <div>
            <div className="demo-panel-title">The summed signal</div>
            <LinePlot
              x={sig.t}
              width={400}
              height={260}
              xLabel="Time (s)"
              yLabel={yLabel}
              yDomain={[-lim / yScale, lim / yScale]}
              series={[
                { y: scaled(asyncTrace), color: 'var(--c-pitfall)', label: 'out of phase' },
                { y: scaled(syncTrace), color: 'var(--accent)', label: 'in phase' },
                { y: scaled(sum), color: 'var(--text)', label: 'sum' },
              ]}
            />
            <p className="demo-note">
              <span style={{ color: 'var(--accent)' }}>■</span> the {big(nSync)} sources in phase (a shared 10 Hz rhythm) ·{' '}
              <span style={{ color: 'var(--c-pitfall)' }}>■</span> the {big(nAsync)} others (random phases and frequencies) · <b>■</b> what the electrode sees
            </p>
          </div>
          <div>
            <div className="demo-panel-title">How each part grows with N</div>
            <LogLog n={n} p={p} />
          </div>
        </div>
      ) : (
        <p className="demo-readout">Computing…</p>
      )}
      <div className="demo-readout">
        <span>
          in phase: amplitude <b>{big(ampSync)}</b>
        </span>
        <span>
          out of phase: amplitude ≈ √{big(nAsync)} = <b>{big(ampAsync)}</b>
        </span>
        <span>
          {p > 0 && p < 100 ? (
            <>
              in-phase part larger once N &gt; <b>{big(cross)}</b>
            </>
          ) : p === 0 ? (
            <>no source in phase</>
          ) : (
            <>all sources in phase</>
          )}
        </span>
      </div>
      <p className="demo-note">
        Each source contributes a signal of amplitude 1 at the electrode. ‘Amplitude’ of the out-of-phase part is √2 times its standard deviation, which
        equals √N on average, so the two parts are compared on the same footing.
      </p>
      <CodeBlock code={synchronyCode(n, p / 100)} title="Python equivalent of the current settings" />
    </div>
  );
}
