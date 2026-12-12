/**
 * PAC explorer: simulated 6 Hz phase – 80 Hz amplitude coupling. Comodulogram of the modulation
 * index, amplitude per phase bin at (6, 80) Hz, and every estimator with a surrogate test.
 */
import { useEffect, useMemo, useState } from 'react';
import {
  N_BINS,
  PAC_ESTIMATORS,
  PAC_LABELS,
  ampBand,
  binnedAmplitude,
  pacSignals,
  pacStat,
  phaseBand,
  preparePac,
  simulatePac,
  surrogateShifts,
} from '../../../lib/dsp/pac';
import CodeBlock from '../CodeBlock';
import { LinePlot, Segmented, Slider } from '../ui';
import PacComodPlot from './PacComodPlot';
import { comodAsync } from './comod';
import { pacExplorerCode } from './code/pac';

const SFREQ = 512;
const N = 16384;
const EDGE = 512;
const PF = Array.from({ length: 13 }, (_, i) => 2 + i);
const AF = Array.from({ length: 13 }, (_, i) => 30 + 10 * i);

/** Three significant digits; very small values in exponent form so the table fits a phone. */
const compact = (v: number) => (v !== 0 && Math.abs(v) < 1e-3 ? v.toExponential(2) : v.toPrecision(3));

export default function PacExplorer() {
  const [coupling, setCoupling] = useState(0.5);
  const [shape, setShape] = useState<'mono' | 'bi'>('mono');
  const [mode, setMode] = useState<'fixed' | 'scaled'>('fixed');
  const [width, setWidth] = useState(14);
  const [seed, setSeed] = useState(1);
  const widthFor = (fp: number) => (mode === 'scaled' ? 2 * (fp + 1) : width);

  const sim = useMemo(
    () =>
      simulatePac({
        sfreq: SFREQ,
        n: N,
        fSlow: 6,
        slowAmp: 1,
        fFast: 80,
        fastHalfWidth: 10,
        fastAmp: 0.15,
        coupling,
        couplingShape: shape,
        noise: 1,
        seed,
      }),
    [coupling, shape, seed],
  );

  const w6 = widthFor(6);
  const res = useMemo(() => {
    const s = pacSignals(sim.x, SFREQ, phaseBand(6), ampBand(80, w6), EDGE);
    const p = preparePac(s);
    const shifts = surrogateShifts(p.n, 200, SFREQ, 7);
    const stats = PAC_ESTIMATORS.map((e) => ({ e, ...pacStat(p, e, shifts) }));
    const dist = Array.from(binnedAmplitude(p.bins, p.amp, N_BINS));
    return { stats, dist };
  }, [sim, w6]);

  const [comod, setComod] = useState<Float64Array[] | null>(null);
  const [busy, setBusy] = useState(true);
  useEffect(() => {
    setBusy(true);
    let job: ReturnType<typeof comodAsync> | null = null;
    const t = setTimeout(() => {
      job = comodAsync(sim.x, SFREQ, PF, AF, widthFor, EDGE, (_, partial) => setComod(partial.map((r) => r.slice())));
      job.done.then((out) => {
        if (out) setBusy(false);
      });
    }, 200);
    return () => {
      clearTimeout(t);
      job?.cancel();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sim, mode, width]);

  const centres = Array.from({ length: N_BINS }, (_, b) => ((b + 0.5) / N_BINS) * 360 - 180);
  const lo = Math.min(0.045, ...res.dist);
  const hi = Math.max(0.067, ...res.dist);
  const comodScaled = comod?.map((r) => Array.from(r, (v) => v * 1000));
  let cmax = 1;
  comodScaled?.forEach((r) => r.forEach((v) => Number.isFinite(v) && (cmax = Math.max(cmax, v))));

  return (
    <div>
      <div className="demo-row">
        <PacComodPlot
          data={comodScaled ?? AF.map(() => PF.map(() => NaN))}
          phaseFreqs={PF}
          ampFreqs={AF}
          vmin={0}
          vmax={cmax}
          colorbarLabel="Modulation index (×10⁻³)"
          title="Comodulogram"
          marker={{ fp: 6, fa: 80, label: 'true' }}
          busy={busy}
        />
        <LinePlot
          title="80 Hz amplitude per 6 Hz phase bin"
          x={centres}
          series={[
            { y: res.dist, color: 'var(--c-pitfall)' },
            { y: res.dist.map(() => 1 / N_BINS), color: 'var(--text-muted)', dashed: true },
          ]}
          dots={res.dist.map((y, i) => ({ x: centres[i], y, color: 'var(--c-pitfall)' }))}
          xDomain={[-180, 180]}
          yDomain={[lo - 0.002, hi + 0.002]}
          xLabel="Phase (degrees; 0 = peak, ±180 = trough)"
          yLabel="Share of amplitude"
          height={300}
          width={420}
        />
      </div>
      <div className="demo-controls">
        <Slider label="True coupling strength" min={0} max={1} step={0.05} value={coupling} onChange={setCoupling} />
        <Segmented
          label="Preferred phases"
          value={shape}
          onChange={setShape}
          options={[
            { value: 'mono', label: 'one (trough)' },
            { value: 'bi', label: 'two (peak and trough)' },
          ]}
        />
        <Segmented
          label="Amplitude band width"
          value={mode}
          onChange={setMode}
          options={[
            { value: 'fixed', label: 'fixed' },
            { value: 'scaled', label: '± (phase freq. + 1) Hz' },
          ]}
        />
        {mode === 'fixed' && <Slider label="Amplitude band width" min={4} max={40} step={2} unit="Hz" value={width} onChange={setWidth} />}
        <div>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>
            New signal
          </button>
        </div>
      </div>
      <table className="demo-table">
        <thead>
          <tr>
            <th style={{ textAlign: 'left' }}>Estimator: 6 Hz phase, {80 - w6 / 2}–{80 + w6 / 2} Hz amplitude</th>
            <th>Value</th>
            <th>z vs surrogates</th>
            <th>p</th>
          </tr>
        </thead>
        <tbody>
          {res.stats.map((s) => (
            <tr key={s.e}>
              <td>{PAC_LABELS[s.e]}</td>
              <td style={{ fontFamily: 'var(--font-mono)', textAlign: 'right' }}>{compact(s.value)}</td>
              <td style={{ fontFamily: 'var(--font-mono)', textAlign: 'right' }}>{s.z.toFixed(1)}</td>
              <td style={{ fontFamily: 'var(--font-mono)', textAlign: 'right', color: s.p < 0.05 ? 'var(--accent)' : undefined }}>{s.p.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="demo-note">
        200 surrogates: the 80 Hz amplitude shifted in time by at least 1 s relative to the 6 Hz phase. The smallest possible p is 1/201 ≈ 0.005.
      </p>
      <CodeBlock
        code={pacExplorerCode({ seed, coupling, shape, width: mode === 'scaled' ? null : width })}
        title="Python (MNE filters, numpy estimators): the same signal and analysis"
        note="The printed values match the table."
      />
    </div>
  );
}
