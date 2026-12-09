/**
 * Spectrum builder: an aperiodic component (offset, exponent, knee) plus one Gaussian peak, compared
 * with a fixed reference spectrum. Shows how fixed-band power and band ratios change when only the
 * aperiodic component changes, and that the flattened (periodic) part does not.
 */
import { useEffect, useMemo, useState } from 'react';
import { aperiodicCurve, gaussians, specparam } from '../../../lib/dsp/specparam';
import { Checkbox, LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { builderCode, type SpectrumParams } from './code/aperiodic';

const FREQS = Array.from({ length: 89 }, (_, i) => 1 + 0.5 * i); // 1–45 Hz
const REF: SpectrumParams = { offset: 2, exponent: 1.5, kneeHz: 0, cf: 10, height: 0.6, bw: 2 };
const BANDS: { name: string; lo: number; hi: number }[] = [
  { name: 'theta', lo: 4, hi: 8 },
  { name: 'alpha', lo: 8, hi: 12 },
  { name: 'beta', lo: 13, hi: 30 },
];

function build(p: SpectrumParams) {
  const knee = p.kneeHz > 0 ? p.kneeHz ** p.exponent : 0;
  const ap = aperiodicCurve(FREQS, p.offset, knee, p.exponent, p.kneeHz > 0 ? 'knee' : 'fixed');
  const pk = gaussians(FREQS, [p.cf, p.height, p.bw / 2]);
  return { ap, log: ap.map((v, i) => v + pk[i]), periodic: pk };
}

function bandPower(log: number[], lo: number, hi: number): number {
  let s = 0;
  let n = 0;
  FREQS.forEach((f, i) => {
    if (f >= lo && f <= hi) {
      s += 10 ** log[i];
      n++;
    }
  });
  return s / n;
}

export default function APSpectrumBuilder() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [offset, setOffset] = useState(2);
  const [exponent, setExponent] = useState(1.1);
  const [kneeHz, setKneeHz] = useState(0);
  const [cf, setCf] = useState(10);
  const [height, setHeight] = useState(0.6);
  const [bw, setBw] = useState(2);
  const [logLog, setLogLog] = useState(true);
  const cur: SpectrumParams = { offset, exponent, kneeHz, cf, height, bw };

  const res = useMemo(() => {
    if (!ready) return null;
    const r = build(REF);
    const c = build(cur);
    const bands = BANDS.map((b) => ({ ...b, ref: bandPower(r.log, b.lo, b.hi), cur: bandPower(c.log, b.lo, b.hi) }));
    const tbr = (x: typeof bands, k: 'ref' | 'cur') => x[0][k] / x[2][k];
    const fit = specparam(FREQS, c.log, { peakWidthLimits: [1, 8], maxNPeaks: 4, aperiodicMode: kneeHz > 0 ? 'knee' : 'fixed' });
    return { r, c, bands, tbrRef: tbr(bands, 'ref'), tbrCur: tbr(bands, 'cur'), fit };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, offset, exponent, kneeHz, cf, height, bw]);

  const reset = () => {
    setOffset(REF.offset);
    setExponent(REF.exponent);
    setKneeHz(REF.kneeHz);
    setCf(REF.cf);
    setHeight(REF.height);
    setBw(REF.bw);
  };

  const controls = (
    <>
      <div className="demo-sub">Aperiodic component</div>
      <div className="demo-controls">
        <Slider label="Offset" value={offset} min={1} max={3} step={0.05} format={(v) => v.toFixed(2)} unit="log10 µV²/Hz" onChange={setOffset} />
        <Slider label="Exponent" value={exponent} min={0.5} max={3} step={0.05} format={(v) => v.toFixed(2)} onChange={setExponent} />
        <Slider label="Knee" value={kneeHz} min={0} max={20} step={1} format={(v) => (v === 0 ? 'none' : `${v} Hz`)} onChange={setKneeHz} />
      </div>
      <div className="demo-sub">Alpha peak</div>
      <div className="demo-controls">
        <Slider label="Centre frequency" value={cf} min={6} max={14} step={0.5} unit="Hz" onChange={setCf} />
        <Slider label="Height above the 1/f" value={height} min={0} max={1.2} step={0.05} format={(v) => v.toFixed(2)} unit="log10" onChange={setHeight} />
        <Slider label="Bandwidth" value={bw} min={1} max={6} step={0.5} unit="Hz" onChange={setBw} />
      </div>
      <div className="demo-controls">
        <Checkbox label="Log-log axes" checked={logLog} onChange={setLogLog} />
        <button type="button" className="demo-button" onClick={reset}>Same as reference</button>
      </div>
    </>
  );
  const code = <CodeBlock code={builderCode(REF, cur)} title="NumPy + specparam equivalent of the current settings" />;

  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Building the spectra…</p>
        {code}
      </div>
    );

  const R = 'var(--text-muted)';
  const C = 'var(--accent)';
  const ratio = (a: number, b: number) => `×${fmt(a / b, 2)}`;
  return (
    <div>
      {controls}
      <div className="demo-panel-title">Power spectrum (log10 power)</div>
      <LinePlot
        x={FREQS}
        xLog={logLog}
        xDomain={[1, 45]}
        height={260}
        xLabel="Frequency (Hz)"
        yLabel="log10 µV²/Hz"
        spans={BANDS.map((b) => ({ x0: b.lo, x1: b.hi, label: b.name, color: 'var(--text-muted)' }))}
        series={[
          { y: res.r.log, color: R },
          { y: res.c.log, color: C },
          { y: res.c.ap, color: C, dashed: true },
        ]}
      />
      <div className="demo-legend">
        <span style={{ ['--sw' as string]: R }}>reference (offset 2, exponent 1.5, alpha 0.6 at 10 Hz)</span>
        <span style={{ ['--sw' as string]: C }}>current spectrum</span>
        <span style={{ ['--sw' as string]: C }}>its aperiodic component (dashed)</span>
      </div>
      <div className="demo-panel-title">After removing the aperiodic component (the periodic part)</div>
      <LinePlot
        x={FREQS}
        xLog={logLog}
        xDomain={[1, 45]}
        height={150}
        xLabel="Frequency (Hz)"
        yLabel="log10 above 1/f"
        yDomain={[0, 1.3]}
        series={[
          { y: res.r.periodic, color: R },
          { y: res.c.periodic, color: C },
        ]}
      />
      <div className="demo-readout">
        {res.bands.map((b) => (
          <span key={b.name}>
            {b.name} ({b.lo}–{b.hi} Hz): <b>{fmt(b.ref, 2)}</b> → <b>{fmt(b.cur, 2)}</b> µV²/Hz ({ratio(b.cur, b.ref)})
          </span>
        ))}
      </div>
      <div className="demo-readout">
        <span>
          theta/beta ratio: <b>{fmt(res.tbrRef, 2)}</b> → <b>{fmt(res.tbrCur, 2)}</b>
        </span>
        <span>
          alpha peak above the 1/f: <b>{REF.height.toFixed(2)}</b> → <b>{height.toFixed(2)}</b> log10
        </span>
      </div>
      <div className="demo-readout">
        <span>
          specparam fit of the current spectrum: offset <b>{res.fit.aperiodic.offset.toFixed(2)}</b>
          {kneeHz > 0 && (
            <>
              , knee <b>{fmt(res.fit.aperiodic.knee, 2)}</b> (≈ <b>{fmt(res.fit.aperiodic.knee ** (1 / res.fit.aperiodic.exponent), 2)}</b> Hz)
            </>
          )}
          , exponent <b>{res.fit.aperiodic.exponent.toFixed(2)}</b>
          {res.fit.peaks.length > 0
            ? `; peak at ${res.fit.peaks[0].cf.toFixed(1)} Hz, height ${res.fit.peaks[0].pw.toFixed(2)}, bandwidth ${res.fit.peaks[0].bw.toFixed(1)} Hz`
            : '; no peak'}
        </span>
      </div>
      {code}
    </div>
  );
}
