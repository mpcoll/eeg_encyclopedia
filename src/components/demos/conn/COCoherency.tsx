/**
 * Complex coherency of two simulated signals on the unit disk: coupling, phase lag, noise, zero-lag
 * leakage and the number of epochs, with the value expected from infinitely many epochs.
 */
import { useMemo, useState } from 'react';
import { Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { measureDistribution, pairCoherency, pairMeasures, simulatePair, type PairParams } from './connSim';
import { coherencyCode } from './code/coherence';

/** Coherency expected with infinitely many epochs, for the model in connSim.simulatePair. */
export function trueCoherency(p: Omit<PairParams, 'seed' | 'nEpochs'>): { re: number; im: number } {
  const s2 = Number.isFinite(p.snr) ? 1 / p.snr : 0;
  const phi = (p.lagDeg * Math.PI) / 180;
  const m = p.mix;
  const c = p.coupling;
  const re = (1 - m) * c * Math.cos(phi) + m * (1 + s2);
  const im = (1 - m) * c * Math.sin(phi);
  const pxx = 1 + s2;
  const pyy = ((1 - m) ** 2 + m * m) * (1 + s2) + 2 * m * (1 - m) * c * Math.cos(phi);
  const d = Math.sqrt(pxx * pyy);
  return { re: re / d, im: im / d };
}

export default function COCoherency() {
  const [coupling, setCoupling] = useState(0.6);
  const [lag, setLag] = useState(45);
  const [snrDb, setSnrDb] = useState(0);
  const [mix, setMix] = useState(0);
  const [nEpochs, setNEpochs] = useState(50);
  const [seed, setSeed] = useState(1);
  const snr = 10 ** (snrDb / 10);
  const params = { nEpochs, coupling, lagDeg: lag, snr, mix };
  const sample = useMemo(() => simulatePair({ ...params, seed }), [nEpochs, coupling, lag, snr, mix, seed]);
  const est = useMemo(() => pairCoherency(sample), [sample]);
  const meas = useMemo(() => pairMeasures(sample, ['coh', 'imcoh', 'lagged']), [sample]);
  const truth = trueCoherency(params);
  const nullHi = useMemo(() => measureDistribution({ nEpochs, coupling: 0, lagDeg: 0, snr: Infinity, mix: 0 }, ['coh'], 200, 5000).coh.hi, [nEpochs]);

  const S = 280;
  const c = S / 2;
  const R = S / 2 - 24;
  const X = (v: number) => c + R * v;
  const Y = (v: number) => c - R * v;
  const tLag = truth.im * truth.im / Math.max(1e-12, 1 - truth.re * truth.re);
  return (
    <div>
      <div className="demo-pair" style={{ alignItems: 'start' }}>
        <div>
          <div className="demo-panel-title">Coherency on the unit disk</div>
          <svg className="demo-plot" viewBox={`0 0 ${S} ${S}`} role="img" aria-label="Complex coherency plotted on the unit disk" style={{ maxWidth: 320, display: 'block', margin: '0 auto' }}>
            <circle cx={c} cy={c} r={R} fill="none" stroke="var(--border)" />
            <circle cx={c} cy={c} r={R * nullHi} fill="var(--text-muted)" fillOpacity={0.12} stroke="var(--text-muted)" strokeDasharray="3 3" />
            <line x1={c - R - 8} x2={c + R + 8} y1={c} y2={c} className="grid" />
            <line x1={c} x2={c} y1={c - R - 8} y2={c + R + 8} className="grid" />
            <text x={c + R + 2} y={c - 6} className="tick" textAnchor="end">real</text>
            <text x={c + 6} y={c - R - 2} className="tick">imaginary</text>
            <text x={c + R - 2} y={c + 14} className="tick" textAnchor="end">1</text>
            {/* projections of the estimate */}
            <line x1={X(est.re)} y1={Y(est.im)} x2={X(est.re)} y2={c} stroke="var(--fig-accent)" strokeDasharray="2 3" />
            <line x1={X(est.re)} y1={Y(est.im)} x2={c} y2={Y(est.im)} stroke="var(--c-pitfall)" strokeDasharray="2 3" />
            <line x1={c} y1={c} x2={X(est.re)} y2={Y(est.im)} stroke="var(--text)" strokeWidth={2} />
            <circle cx={X(truth.re)} cy={Y(truth.im)} r={7} fill="none" stroke="var(--text)" strokeWidth={1.5} />
            <circle cx={X(est.re)} cy={Y(est.im)} r={5} fill="var(--accent)" />
          </svg>
          <div className="demo-legend">
            <span style={{ ['--sw' as string]: 'var(--accent)' }}>estimate from {nEpochs} epochs</span>
            <span style={{ ['--sw' as string]: 'var(--text)' }}>expected with infinitely many epochs (ring)</span>
            <span style={{ ['--sw' as string]: 'var(--text-muted)' }}>95% of estimates for independent signals</span>
          </div>
        </div>
        <div>
          <div className="demo-controls" style={{ gridTemplateColumns: '1fr' }}>
            <Slider label="Coupling of the two sources" value={coupling} min={0} max={1} step={0.05} format={(v) => v.toFixed(2)} onChange={setCoupling} />
            <Slider label="Phase lag of y behind x" value={lag} min={0} max={180} step={5} format={(v) => `${v}°`} onChange={setLag} />
            <Slider label="Signal-to-noise ratio" value={snrDb} min={-10} max={20} step={1} format={(v) => `${v} dB`} onChange={setSnrDb} />
            <Slider label="Zero-lag leakage of x into y" value={mix} min={0} max={0.8} step={0.05} format={(v) => v.toFixed(2)} onChange={setMix} />
            <Slider label="Epochs" value={nEpochs} min={5} max={400} step={5} onChange={setNEpochs} />
            <div>
              <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>
                Draw new epochs
              </button>
            </div>
          </div>
        </div>
      </div>
      <div className="demo-readout">
        <span>
          coherence <b>{meas.coh.toFixed(2)}</b> (expected <b>{Math.hypot(truth.re, truth.im).toFixed(2)}</b>; independent signals stay below <b>{nullHi.toFixed(2)}</b> 95% of the time)
        </span>
        <span>
          imaginary coherency <b>{meas.imcoh.toFixed(2)}</b> (expected <b>{truth.im.toFixed(2)}</b>)
        </span>
        <span>
          lagged coherence <b>{meas.lagged.toFixed(2)}</b> (expected <b>{tLag.toFixed(2)}</b>)
        </span>
        <span>
          phase of the coherency <b>{((Math.atan2(est.im, est.re) * 180) / Math.PI).toFixed(0)}°</b>
        </span>
      </div>
      <CodeBlock code={coherencyCode({ ...params, snrDb, seed })} title="Python: the same simulated epochs and the three measures" />
    </div>
  );
}
