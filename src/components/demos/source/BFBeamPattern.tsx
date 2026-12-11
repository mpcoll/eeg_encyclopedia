/**
 * What a beamformer is, on the toy head of the "The inverse problem" page: a set of electrode weights
 * (a spatial filter) with gain one at its target. Its beam pattern, the gain for a source at every
 * location, shows the null it places on a second active source, which a fixed filter built from the
 * leadfield alone does not; and how the null turns into cancellation of the target when the two
 * sources are correlated. Computation in src/lib/dsp/bfToy.ts.
 */
import { useEffect, useMemo, useState } from 'react';
import { LinePlot, Segmented, Slider } from '../ui';
import CodeBlock from '../CodeBlock';
import { CORTEX_RADIUS, SOURCE_DEG, toyLeadfield } from '../../../lib/dsp/toyInverse';
import { beamPattern, column, dataCov, filterOutput, fixedWeights, lcmvWeights, outputPower, sourceTimeCourses, type TwoSources } from '../../../lib/dsp/bfToy';
import { SOURCE_CM, ToyHead } from './ipShared';
import { beamPatternCode } from './code/beamformers';

type FilterKind = 'lcmv' | 'fixed';
const N_ELEC = 32;
const FS = 250;
const N_T = 250;
const A1 = 10;
const SIGMA = 0.5;
const fx = (v: number, d: number) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d);
const nearestSource = (cm: number) => SOURCE_CM.reduce((best, v, i) => (Math.abs(v - cm) < Math.abs(SOURCE_CM[best] - cm) ? i : best), 0);
/** Orange and blue code the sign of weights and gains, so the two sources get their own colours. */
const COL_TARGET = 'var(--c-decide)';
const COL_SECOND = 'var(--c-choose)';

export default function BFBeamPattern() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [kind, setKind] = useState<FilterKind>('lcmv');
  const [targetCm, setTargetCm] = useState(-1.5);
  const [secondCm, setSecondCm] = useState(1.5);
  const [ratio, setRatio] = useState(2);
  const [rho, setRho] = useState(0);

  const L = useMemo(() => (ready ? toyLeadfield(N_ELEC) : null), [ready]);
  const p: TwoSources = useMemo(
    () => ({ target: nearestSource(targetCm), second: nearestSource(secondCm), a1: A1, a2: A1 * ratio, rho, sigma: SIGMA }),
    [targetCm, secondCm, ratio, rho],
  );
  const res = useMemo(() => {
    if (!L) return null;
    const g = column(L, p.target);
    const w = { lcmv: lcmvWeights(dataCov(L, p), g), fixed: fixedWeights(g) };
    const pattern = { lcmv: beamPattern(L, w.lcmv), fixed: beamPattern(L, w.fixed) };
    const power = { lcmv: outputPower(L, w.lcmv, p), fixed: outputPower(L, w.fixed, p) };
    const tc = sourceTimeCourses(N_T, FS, p.rho);
    const out = filterOutput(L, w[kind], p, tc.s1, tc.s2);
    const n = out.length;
    let so = 0;
    let st = 0;
    let sot = 0;
    for (let i = 0; i < n; i++) {
      so += out[i] * out[i];
      st += tc.s1[i] * tc.s1[i];
      sot += out[i] * tc.s1[i];
    }
    return { w, pattern, power, tc, out, corr: sot / Math.sqrt(so * st) };
  }, [L, p, kind]);

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented<FilterKind>
          label="Filter"
          value={kind}
          onChange={setKind}
          options={[
            { value: 'lcmv', label: 'Beamformer (LCMV)' },
            { value: 'fixed', label: 'Fixed (leadfield only)' },
          ]}
        />
      </div>
      <div className="demo-controls">
        <Slider label="Target" value={targetCm} min={-8} max={8} step={0.1} unit="cm" format={(v) => v.toFixed(1)} onChange={setTargetCm} />
        <Slider label="Second source" value={secondCm} min={-8} max={8} step={0.1} unit="cm" format={(v) => v.toFixed(1)} onChange={setSecondCm} />
        <Slider label="Second source strength" value={ratio} min={0} max={4} step={0.1} unit="× the target" format={(v) => v.toFixed(1)} onChange={setRatio} />
        <Slider label="Correlation between the two sources" value={rho} min={0} max={1} step={0.01} format={(v) => v.toFixed(2)} onChange={setRho} />
      </div>
    </>
  );
  const code = <CodeBlock title="The toy beamformer in NumPy, with MNE’s spherical head" code={beamPatternCode({ target: p.target, second: p.second, a2: p.a2, rho: p.rho })} />;
  if (!L || !res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const w = res.w[kind];
  const pw = res.power[kind];
  const other: FilterKind = kind === 'lcmv' ? 'fixed' : 'lcmv';
  const label = { lcmv: 'beamformer (LCMV)', fixed: 'fixed filter' };
  const same = p.target === p.second;
  const marker = (i: number, color: string, text: string, below: boolean) => (sx: (x: number) => number, sz: (z: number) => number) => {
    const th = (SOURCE_DEG[i] * Math.PI) / 180;
    const r = CORTEX_RADIUS - 0.013;
    const x = sx(r * Math.sin(th));
    const y = sz(r * Math.cos(th));
    return (
      <g key={text}>
        <circle cx={sx(CORTEX_RADIUS * Math.sin(th))} cy={sz(CORTEX_RADIUS * Math.cos(th))} r={6} fill="none" stroke={color} strokeWidth={2} />
        <text x={x} y={y + (below ? 12 : 0)} textAnchor="middle" style={{ fontSize: 11, fill: color, fontWeight: 600 }}>
          {text}
        </text>
      </g>
    );
  };
  const outRms = Math.sqrt(pw.total);
  const pattern = Array.from(res.pattern[kind]);
  const yMax = Math.max(1.25, ...pattern.map(Math.abs), ...Array.from(res.pattern[other], Math.abs));
  const ms = Array.from(res.tc.t, (v) => v * 1000);

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <ToyHead
            arc={pattern}
            arcMax={1}
            nElec={N_ELEC}
            elecValues={w}
            title={`The ${label[kind]}: weights and beam pattern`}
            ariaLabel={`Cross-section of the toy head. Electrodes are coloured by the weights of the ${label[kind]}, the cortex by its gain for a source at each location: 1 at the target, ${fx(pw.gain2, 2)} at the second source.`}
          >
            {(sx, sz) => (
              <>
                {marker(p.target, COL_TARGET, 'target', false)(sx, sz)}
                {!same && marker(p.second, COL_SECOND, 'second', Math.abs(SOURCE_CM[p.target] - SOURCE_CM[p.second]) < 2)(sx, sz)}
              </>
            )}
          </ToyHead>
          <p className="demo-note" style={{ marginTop: 0 }}>
            Dots: the filter’s weight at each electrode (orange positive, blue negative; stronger colour, larger weight). The output is the weighted sum of the
            electrodes. Coloured arc: the beam pattern, the gain of the filter for a source at each location of the cortex.
          </p>
        </div>
        <div>
          <LinePlot
            x={SOURCE_CM}
            series={[
              { y: pattern, color: 'var(--fig-ink)', label: label[kind] },
              { y: Array.from(res.pattern[other]), color: 'var(--text-muted)', dashed: true, label: label[other] },
            ]}
            vlines={[{ x: SOURCE_CM[p.target], color: COL_TARGET, label: 'target' }, ...(same ? [] : [{ x: SOURCE_CM[p.second], color: COL_SECOND, label: 'second' }])]}
            dots={[
              { x: SOURCE_CM[p.target], y: 1, color: COL_TARGET },
              { x: SOURCE_CM[p.second], y: pw.gain2, color: COL_SECOND },
            ]}
            yDomain={[-yMax, yMax]}
            xLabel="Position along the cortex (cm from the vertex)"
            yLabel="gain"
            width={400}
            height={220}
            title="Beam pattern"
          />
          <LinePlot
            x={ms}
            series={[
              { y: Array.from(res.out), color: 'var(--fig-ink)', label: 'filter output' },
              { y: Array.from(res.tc.s1, (v) => v * A1), color: COL_TARGET, dashed: true, label: 'target (true)' },
            ]}
            xLabel="Time (ms)"
            yLabel="nA·m"
            width={400}
            height={190}
            title="Output of the filter and the true target"
          />
        </div>
      </div>
      <div className="demo-readout">
        <span>
          Gain at the second source: <b>{fx(pw.gain2, 2)}</b>
        </span>
        <span>
          Output RMS: <b>{fx(outRms, 1)}</b> nA·m (target alone {A1})
        </span>
        <span>
          From the second source: <b>{fx(Math.sqrt(pw.second), 1)}</b> nA·m RMS
        </span>
        <span>
          Correlation of output and target: <b>{res.corr.toFixed(2)}</b>
        </span>
      </div>
      <p className="demo-note">
        Both filters pass the target with gain 1. The dashed curve is the other filter’s beam pattern. Output variance of the {label[kind]}: target{' '}
        {fx(pw.target, 1)}, second source {fx(pw.second, 1)}, cross term {fx(pw.cross, 1)}, noise {fx(pw.noise, 1)} (nA·m²); the cross term is negative when the
        filter cancels part of the target with the correlated second source.
      </p>
      {code}
    </div>
  );
}
