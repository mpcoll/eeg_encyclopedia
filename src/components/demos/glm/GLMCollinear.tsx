/**
 * Simulated: two correlated predictors. Correlation inflates the standard errors (VIF); leaving a
 * correlated predictor out biases the other one's beta (omitted-variable bias).
 */
import { useMemo, useState } from 'react';
import { LinePlot, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { ols, row, toMatrix, vif } from '../../../lib/dsp/glm';
import { gaussian, rng } from '../../../lib/dsp/random';
import { Legend, WrapSeg } from './glmShared';
import { collinearCode } from './code/glm';

type Which = 'both' | 'x1';

export function simulateCollinear(p: { r: number; nTrials: number; beta2: number; model: Which; seed: number }) {
  const randn = gaussian(rng(p.seed));
  const times = Float64Array.from({ length: 100 }, (_, k) => -0.2 + k * 0.01);
  const effect = Float64Array.from(times, (t) => 2 * Math.exp(-((t - 0.3) ** 2) / (2 * 0.06 ** 2)));
  const N = p.nTrials;
  const x1 = new Float64Array(N);
  const x2 = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const z1 = randn();
    const z2 = randn();
    x1[i] = z1;
    x2[i] = p.r * z1 + Math.sqrt(1 - p.r * p.r) * z2;
  }
  const T = times.length;
  const Y = new Float64Array(N * T);
  for (let i = 0; i < N; i++) for (let k = 0; k < T; k++) Y[i * T + k] = x1[i] * effect[k] + x2[i] * ((p.beta2 * effect[k]) / 2) + 3 * randn();
  const cols = [
    { name: 'intercept', values: new Float64Array(N).fill(1) },
    { name: 'x1', values: x1 },
    ...(p.model === 'both' ? [{ name: 'x2', values: x2 }] : []),
  ];
  const { X, n, p: q, names } = toMatrix(cols);
  const fit = ols(X, n, q, Y, T, names);
  const v = vif(X, n, q);
  let sr = 0;
  {
    let m1 = 0;
    let m2 = 0;
    for (let i = 0; i < N; i++) {
      m1 += x1[i] / N;
      m2 += x2[i] / N;
    }
    let s12 = 0;
    let s11 = 0;
    let s22 = 0;
    for (let i = 0; i < N; i++) {
      s12 += (x1[i] - m1) * (x2[i] - m2);
      s11 += (x1[i] - m1) ** 2;
      s22 += (x2[i] - m2) ** 2;
    }
    sr = s12 / Math.sqrt(s11 * s22);
  }
  const k300 = 50;
  return {
    times,
    effect,
    b1: row(fit.beta, 1, T),
    se1: row(fit.stderr, 1, T),
    b2: p.model === 'both' ? row(fit.beta, 2, T) : null,
    se2: p.model === 'both' ? row(fit.stderr, 2, T) : null,
    vif: p.model === 'both' ? v[1] : 1,
    sampleR: sr,
    b1At300: fit.beta[1 * T + k300],
    se1At300: fit.stderr[1 * T + k300],
    b2At300: p.model === 'both' ? fit.beta[2 * T + k300] : NaN,
  };
}

export default function GLMCollinear() {
  const [r, setR] = useState(0.8);
  const [nTrials, setN] = useState(100);
  const [beta2, setBeta2] = useState<'0' | '1'>('0');
  const [model, setModel] = useState<Which>('both');
  const [seed, setSeed] = useState(1);
  const b2 = beta2 === '1' ? 1 : 0;
  const s = useMemo(() => simulateCollinear({ r, nTrials, beta2: b2, model, seed }), [r, nTrials, b2, model, seed]);
  const tMs = Array.from(s.times, (t) => Math.round(t * 1000));
  const A = 'var(--accent)';
  const B = 'var(--c-pitfall)';
  const band = (b: Float64Array, se: Float64Array, sign: 1 | -1) => Array.from(b, (v, k) => v + sign * 2 * se[k]);
  const series = [
    { y: Array.from(s.effect), color: 'var(--text-muted)', dashed: true },
    { y: Array.from(s.b1), color: A },
    { y: band(s.b1, s.se1, 1), color: A, dashed: true },
    { y: band(s.b1, s.se1, -1), color: A, dashed: true },
  ];
  if (s.b2 && s.se2) series.push({ y: Array.from(s.b2), color: B }, { y: band(s.b2, s.se2, 1), color: B, dashed: true }, { y: band(s.b2, s.se2, -1), color: B, dashed: true });
  return (
    <div>
      <div className="demo-controls">
        <Slider label="Correlation between x1 and x2" value={r} min={0} max={0.99} step={0.01} onChange={setR} format={(v) => v.toFixed(2)} />
        <Slider label="Trials" value={nTrials} min={30} max={400} step={10} onChange={setN} />
        <WrapSeg<'0' | '1'>
          label="True effect of x2"
          options={[
            { value: '0', label: 'None' },
            { value: '1', label: '1 µV at 300 ms' },
          ]}
          value={beta2}
          onChange={setBeta2}
        />
        <WrapSeg<Which>
          label="Model"
          options={[
            { value: 'both', label: 'x1 and x2' },
            { value: 'x1', label: 'x1 only' },
          ]}
          value={model}
          onChange={setModel}
        />
        <div>
          <div className="demo-sub">Noise</div>
          <button type="button" className="demo-button" onClick={() => setSeed(seed + 1)}>
            New sample
          </button>
        </div>
      </div>
      <LinePlot x={tMs} height={240} xLabel="Time (ms)" yLabel="beta (µV per unit)" vlines={[{ x: 300 }]} series={series} />
      <Legend
        items={[
          { label: 'true effect of x1', color: 'var(--text-muted)', dashed: true },
          { label: 'beta of x1 (dashed: ± 2 SE)', color: A },
          ...(s.b2 ? [{ label: 'beta of x2', color: B }] : []),
        ]}
      />
      <div className="demo-readout">
        <span>
          sample r = <b>{fmt(s.sampleR, 2)}</b>
          {model === 'both' ? (
            <>
              , VIF = <b>{fmt(s.vif, 2)}</b> (SE × <b>{fmt(Math.sqrt(s.vif), 2)}</b>)
            </>
          ) : null}
        </span>
        <span>
          x1 at 300 ms: <b>{fmt(s.b1At300, 3)}</b> µV (true 2), SE <b>{fmt(s.se1At300, 2)}</b>
        </span>
        {model === 'both' ? (
          <span>
            x2 at 300 ms: <b>{fmt(s.b2At300, 3)}</b> µV (true {b2})
          </span>
        ) : null}
      </div>
      <p className="demo-note">
        Simulated single trials: y = x1·(2 µV Gaussian at 300 ms) + x2·(half that, scaled by the true effect of x2) + 3 µV white noise, with x1 and x2
        standard-normal and correlated by the slider value in the population. Each new sample redraws predictors and noise.
      </p>
      <CodeBlock title="NumPy equivalent of the current settings" code={collinearCode({ r, nTrials, beta2: b2, model, seed })} />
    </div>
  );
}
