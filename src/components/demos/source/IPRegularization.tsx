/**
 * Ill-posedness: without regularization the minimum-norm estimate fits the noise and explodes.
 * The regularization parameter λ trades data fit for stability; the L-curve shows the trade-off.
 */
import { useEffect, useMemo, useState } from 'react';
import { Checkbox, LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { gaussian, rng } from '../../../lib/dsp/random';
import { apply, discrepancy, gaussPrior, gaussSolve, norm, sub, svd, toyLeadfield, unitNoise } from '../../../lib/dsp/toyInverse';
import { SOURCE_CM, presetSources, type Preset } from './ipShared';
import { regularizationCode } from './code/inverseProblem';

const M = 32;
const SUP: Record<string, string> = { '-': '⁻', '.': '·', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
/** 10 to a power, written with superscripts: pow10(-2.5) = '10⁻²·⁵'. */
const pow10 = (e: number, digits = 1) => '10' + e.toFixed(digits).split('').map((c) => SUP[c] ?? c).join('');

export default function IPRegularization() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [preset, setPreset] = useState<Preset>('one');
  const [snr, setSnr] = useState(20);
  const [logLam, setLogLam] = useState(-6);
  const [zero, setZero] = useState(false);

  const model = useMemo(() => {
    if (!ready) return null;
    const L = toyLeadfield(M);
    return { L, p: gaussPrior(L, null), s: svd(L).s };
  }, [ready]);

  const data = useMemo(() => {
    if (!model) return null;
    const j = presetSources(preset);
    const clean = apply(model.L, j);
    const rms = norm(clean) / Math.sqrt(M);
    const noise = unitNoise(M, gaussian(rng(3))).map((v) => (v * rms) / snr);
    const d = clean.map((v, i) => v + noise[i]);
    const lmax = model.p.values[0];
    const resAt = (lam: number) => norm(sub(d, apply(model.L, gaussSolve(model.p, d, lam))));
    const lamD = discrepancy(resAt, norm(noise), 1e-12 * lmax, 10 * lmax);
    const curve = Array.from({ length: 111 }, (_, i) => {
      const lam = lmax * 10 ** (-10 + i * 0.1);
      const e = gaussSolve(model.p, d, lam);
      return { x: Math.log10(norm(sub(d, apply(model.L, e)))), y: Math.log10(norm(e)) };
    });
    const eD = gaussSolve(model.p, d, lamD);
    const pt = (lam: number) => {
      const e = gaussSolve(model.p, d, lam);
      return { x: Math.log10(Math.max(1e-12, norm(sub(d, apply(model.L, e))))), y: Math.log10(norm(e)) };
    };
    return { j, d, noise, lmax, lamD, curve, ptD: pt(lamD), eD };
  }, [model, preset, snr]);

  const cur = useMemo(() => {
    if (!model || !data) return null;
    const lam = zero ? 0 : data.lmax * 10 ** logLam;
    const e = gaussSolve(model.p, data.d, lam);
    const r = norm(sub(data.d, apply(model.L, e)));
    let pk = 0;
    let tk = 0;
    for (let i = 0; i < e.length; i++) {
      if (Math.abs(e[i]) > Math.abs(e[pk])) pk = i;
      if (Math.abs(data.j[i]) > Math.abs(data.j[tk])) tk = i;
    }
    return {
      e,
      resid: r / Math.sqrt(M),
      solNorm: norm(e),
      err: norm(sub(e, data.j)) / norm(data.j),
      peakShift: Math.abs(SOURCE_CM[pk] - SOURCE_CM[tk]) * 10,
      pt: { x: Math.log10(Math.max(r, 1e-12)), y: Math.log10(norm(e)) },
    };
  }, [model, data, logLam, zero]);

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented<Preset> label="True sources" value={preset} onChange={setPreset} options={[{ value: 'one', label: 'One source' }, { value: 'patch', label: 'Extended patch' }]} />
        <Slider label="Signal-to-noise ratio (RMS)" value={snr} min={2} max={200} step={1} onChange={setSnr} />
      </div>
      <div className="demo-controls">
        <Slider label="λ (× largest eigenvalue of LLᵀ)" value={logLam} min={-10} max={0} step={0.1} format={(v) => pow10(v)} onChange={(v) => { setLogLam(v); setZero(false); }} />
        <Checkbox label="λ = 0 (no regularization)" checked={zero} onChange={setZero} />
        {data && (
          <button type="button" className="demo-button" style={{ alignSelf: 'end' }} onClick={() => { setLogLam(Math.round(Math.log10(data.lamD / data.lmax) * 10) / 10); setZero(false); }}>
            Fit to the noise level
          </button>
        )}
      </div>
    </>
  );
  const code = <CodeBlock title="Regularized minimum norm and the L-curve, on the toy model" code={regularizationCode(snr)} note="The noise is drawn with NumPy, so the numbers differ slightly from the browser’s." />;
  if (!model || !data || !cur)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );
  const big = Math.max(...cur.e.map(Math.abs));
  const truePeak = Math.max(...data.j.map(Math.abs));
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <LinePlot
            x={SOURCE_CM}
            series={[
              { y: Array.from(data.j), color: 'var(--text-muted)', dashed: true },
              { y: Array.from(cur.e), color: 'var(--fig-neg)' },
            ]}
            yDomain={[-Math.max(big, truePeak) * 1.05, Math.max(big, truePeak) * 1.05]}
            xLabel="Position along the cortex (cm)"
            yLabel="nA·m"
            width={400}
            height={220}
            title="Minimum-norm estimate (blue) and true sources (dashed)"
          />
          <div className="demo-readout">
            <span>
              residual <b>{fmt(cur.resid, 4)}</b> µV RMS (noise {fmt(norm(data.noise) / Math.sqrt(M), 4)})
            </span>
            <span>
              largest moment <b>{big >= 1000 ? big.toExponential(1) : fmt(big, 3)}</b> nA·m (true {fmt(truePeak, 1)})
            </span>
            <span>
              error <b>{cur.err >= 100 ? cur.err.toExponential(1) : fmt(cur.err * 100, 3) + '%'}</b>{cur.err >= 100 ? '×' : ''} of the true pattern
            </span>
          </div>
        </div>
        <div>
          <LinePlot
            x={data.curve.map((c) => c.x)}
            series={[{ y: data.curve.map((c) => c.y), color: 'var(--text-muted)' }]}
            dots={[
              { x: data.ptD.x, y: data.ptD.y, color: 'var(--fig-accent)' },
              { x: cur.pt.x, y: cur.pt.y, color: 'var(--fig-neg)' },
            ]}
            xDomain={[Math.min(...data.curve.map((c) => c.x)), Math.max(...data.curve.map((c) => c.x))]}
            xLabel="log₁₀ residual norm (µV)"
            yLabel="log₁₀ solution norm (nA·m)"
            width={400}
            height={220}
            title="L-curve: λ from 10⁻¹⁰ (top left) to 1 (bottom right)"
          />
          <p className="demo-note" style={{ marginTop: 0 }}>
            Blue dot: the current λ. Green dot: the λ at which the residual equals the noise (the discrepancy principle), λ = {pow10(Math.log10(data.lamD / data.lmax))}. Singular values of the leadfield run from {fmt(model.s[0], 3)} to {fmt(model.s[model.s.length - 1], 1)} µV per nA·m.
          </p>
        </div>
      </div>
      {code}
    </div>
  );
}
