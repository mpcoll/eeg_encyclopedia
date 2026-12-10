/**
 * Same data, different priors: minimum norm, a smoothness prior, sparsity (L1) and the fewest
 * dipoles, each tuned to fit the noisy data to the noise level (discrepancy principle).
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { gaussian, rng } from '../../../lib/dsp/random';
import {
  SOURCE_SPACING,
  apply,
  discrepancy,
  fewDipoles,
  gaussPrior,
  gaussSolve,
  l1Solve,
  maxAlpha,
  norm,
  smoothCov,
  sub,
  toyLeadfield,
  unitNoise,
} from '../../../lib/dsp/toyInverse';
import { PRESET_OPTIONS, SOURCE_CM, electrodeCm, presetSources, type Preset } from './ipShared';
import { priorsCode } from './code/inverseProblem';

type NE = '16' | '32';
const METHODS = [
  { key: 'mn', label: 'Minimum norm', prior: 'the weakest currents (smallest sum of squares)', color: 'var(--c-math)' },
  { key: 'smooth', label: 'Smoothness', prior: 'neighbouring sources are similar (Gaussian prior, 1 cm)', color: 'var(--c-choose)' },
  { key: 'l1', label: 'Sparsity (L1)', prior: 'as few active sources as possible (smallest sum of absolute values)', color: 'var(--c-decide)' },
  { key: 'dip', label: 'Fewest dipoles', prior: '1, 2 or 3 point sources, the fewest that fit', color: 'var(--c-pitfall)' },
] as const;
type Key = (typeof METHODS)[number]['key'];

export function solveAll(L: Float64Array[], d: Float64Array, target: number) {
  const mn = gaussPrior(L, null);
  const sm = gaussPrior(L, smoothCov(0.01));
  const resG = (p: ReturnType<typeof gaussPrior>) => (lam: number) => norm(sub(d, apply(L, gaussSolve(p, d, lam))));
  const lmn = discrepancy(resG(mn), target, 1e-12 * mn.values[0], 10 * mn.values[0]);
  const lsm = discrepancy(resG(sm), target, 1e-12 * sm.values[0], 10 * sm.values[0]);
  const amax = maxAlpha(L, d);
  const alpha = discrepancy((a) => norm(sub(d, apply(L, l1Solve(L, d, a, { iters: 600 })))), target, 1e-6 * amax, amax, 28);
  const fd = fewDipoles(L, d, target);
  const est: Record<Key, Float64Array> = {
    mn: gaussSolve(mn, d, lmn),
    smooth: gaussSolve(sm, d, lsm),
    l1: l1Solve(L, d, alpha, { iters: 3000 }),
    dip: fd.j,
  };
  return { est, nDip: fd.cols.length };
}

export default function IPPriors() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [ne, setNe] = useState<NE>('16');
  const [preset, setPreset] = useState<Preset>('two');
  const [snr, setSnr] = useState(10);
  const [seed, setSeed] = useState(1);

  const res = useMemo(() => {
    if (!ready) return null;
    const M = Number(ne);
    const L = toyLeadfield(M);
    const j = presetSources(preset);
    const clean = apply(L, j);
    const rms = norm(clean) / Math.sqrt(M);
    const noise = unitNoise(M, gaussian(rng(seed))).map((v) => (v * rms) / snr);
    const d = clean.map((v, i) => v + noise[i]);
    const target = norm(noise);
    const { est, nDip } = solveAll(L, d, target);
    const fits = Object.fromEntries(METHODS.map((m) => [m.key, apply(L, est[m.key])])) as Record<Key, Float64Array>;
    const resid = Object.fromEntries(METHODS.map((m) => [m.key, norm(sub(d, fits[m.key])) / Math.sqrt(M)])) as Record<Key, number>;
    const ymax = Math.max(...[j, ...Object.values(est)].flatMap((x) => Array.from(x, Math.abs)));
    return { j, d, est, fits, resid, noiseRms: target / Math.sqrt(M), nDip, ymax, M };
  }, [ready, ne, preset, snr, seed]);

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented<Preset> label="True sources" value={preset} onChange={setPreset} options={PRESET_OPTIONS} />
        <Segmented<NE> label="Electrodes" value={ne} onChange={setNe} options={[{ value: '16', label: '16' }, { value: '32', label: '32' }]} />
      </div>
      <div className="demo-controls">
        <Slider label="Signal-to-noise ratio (RMS)" value={snr} min={2} max={50} step={1} onChange={setSnr} />
        <button type="button" className="demo-button" style={{ alignSelf: 'end' }} onClick={() => setSeed((s) => s + 1)}>
          New noise
        </button>
      </div>
    </>
  );
  const code = <CodeBlock title="The four estimates in NumPy, on the toy model" code={priorsCode(Number(ne), preset, snr)} note="The noise is drawn with NumPy, so the numbers differ slightly from the browser’s." />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );
  const ecm = electrodeCm(res.M);
  const plots = METHODS.map((m) => (
    <div key={m.key}>
      <LinePlot
        x={SOURCE_CM}
        series={[
          { y: Array.from(res.j), color: 'var(--text-muted)', dashed: true },
          { y: Array.from(res.est[m.key]), color: m.color },
        ]}
        yDomain={[-res.ymax * 0.25, res.ymax * 1.05]}
        xLabel="Position along the cortex (cm)"
        yLabel="nA·m"
        width={400}
        height={190}
        title={m.label}
      />
      <p className="demo-note" style={{ marginTop: 0 }}>
        Prior: {m.prior}. Residual <b>{fmt(res.resid[m.key], 3)}</b> µV RMS
        {m.key === 'dip' && `; ${res.nDip} dipole${res.nDip > 1 ? 's' : ''}`}; largest moment <b>{fmt(Math.max(...res.est[m.key].map(Math.abs)), 2)}</b> nA·m.
      </p>
    </div>
  ));
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        {plots[0]}
        {plots[1]}
      </div>
      <div className="demo-pair">
        {plots[2]}
        {plots[3]}
      </div>
      <div className="demo-pair" style={{ alignItems: 'start' }}>
        <LinePlot
          x={ecm}
          series={METHODS.map((m) => ({ y: Array.from(res.fits[m.key]), color: m.color }))}
          dots={ecm.map((x, i) => ({ x, y: res.d[i], color: 'var(--text)' }))}
          xLabel="Position along the scalp (cm)"
          yLabel="µV"
          width={400}
          height={190}
          title="The data (dots) and each estimate’s prediction"
        />
        <p className="demo-note">
          Grey dashed: the true sources (largest moment {fmt(Math.max(...res.j.map(Math.abs)), 1)} nA·m). Each estimate was tuned so that it explains the noisy data exactly as well as the true sources do: its residual equals the noise, {fmt(res.noiseRms, 3)} µV RMS (the few-dipole fit stops at the first number of dipoles that gets there, and is then slightly better). Sources are {fmt(SOURCE_SPACING * 1000, 1)} mm apart. The data cannot tell these four answers apart; only the prior does.
        </p>
      </div>
      {code}
    </div>
  );
}
