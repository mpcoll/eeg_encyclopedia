/**
 * Classic result: LORETA (Pascual-Marqui et al., 1994) chooses the smoothest source distribution,
 * after normalizing each source by the strength of its leadfield. On a 2D slice of the toy head,
 * the unweighted minimum-norm estimate puts every source near the surface, while LORETA finds deep
 * sources at about the right depth, blurred; two nearby sources merge into one blob.
 */
import { useEffect, useMemo, useState } from 'react';
import { Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { inv } from '../../../lib/dsp/ica';
import { apply, gaussPrior, gaussSolve, grid2D, gridLeadfield, loretaCov, type Grid2D } from '../../../lib/dsp/toyInverse';
import { ToyHead, signedStyle } from './ipShared';
import { loretaCode } from './code/inverseProblem';

const M = 32;
type Mode = 'one' | 'two';

function nearest(g: Grid2D, x: number, z: number): number {
  let k = 0;
  let best = Infinity;
  for (let i = 0; i < g.x.length; i++) {
    const d = Math.hypot(g.x[i] - x, g.z[i] - z);
    if (d < best) {
      best = d;
      k = i;
    }
  }
  return k;
}

function GridMap(props: { g: Grid2D; values: Float64Array; truth: number[]; title: string }) {
  const { g, values, truth } = props;
  let pk = 0;
  for (let i = 0; i < values.length; i++) if (Math.abs(values[i]) > Math.abs(values[pk])) pk = i;
  const vmax = Math.abs(values[pk]) || 1;
  return (
    <ToyHead nElec={M} title={props.title} ariaLabel={`${props.title}: estimated source strength on a slice of the head`}>
      {(sx, sz, scale) => (
        <g>
          {Array.from(g.x, (x, i) => {
            const st = signedStyle(values[i], vmax);
            const h = (g.spacing * scale) / 2;
            return <rect key={i} x={sx(x) - h} y={sz(g.z[i]) - h} width={2 * h} height={2 * h} fill={st.color} fillOpacity={st.opacity} />;
          })}
          {truth.map((k) => (
            <g key={`t${k}`} stroke="var(--fig-ink)" strokeWidth={1.6}>
              <line x1={sx(g.x[k]) - 5} y1={sz(g.z[k]) - 5} x2={sx(g.x[k]) + 5} y2={sz(g.z[k]) + 5} />
              <line x1={sx(g.x[k]) - 5} y1={sz(g.z[k]) + 5} x2={sx(g.x[k]) + 5} y2={sz(g.z[k]) - 5} />
            </g>
          ))}
          <circle cx={sx(g.x[pk])} cy={sz(g.z[pk])} r={6} fill="none" stroke="var(--fig-accent)" strokeWidth={1.8} />
        </g>
      )}
    </ToyHead>
  );
}

export default function IPClassicLoreta() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [mode, setMode] = useState<Mode>('one');
  const [depth, setDepth] = useState(5);
  const [angle, setAngle] = useState(20);
  const [sep, setSep] = useState(3);

  const model = useMemo(() => {
    if (!ready) return null;
    const g = grid2D();
    const L = gridLeadfield(g, M);
    return { g, L, mn: gaussPrior(L, null), lo: gaussPrior(L, loretaCov(L, g, inv)) };
  }, [ready]);

  const res = useMemo(() => {
    if (!model) return null;
    const { g, L } = model;
    const at = (deg: number, dep: number) => {
      const r = 0.09 - dep / 100;
      return nearest(g, r * Math.sin((deg * Math.PI) / 180), r * Math.cos((deg * Math.PI) / 180));
    };
    let truth: number[];
    if (mode === 'one') truth = [at(angle, depth)];
    else {
      // Two sources 3 cm deep, `sep` cm apart along the arc through them
      const r = 0.06;
      const half = ((sep / 100 / 2) / r) * (180 / Math.PI);
      truth = [at(-half, 3), at(half, 3)];
    }
    const j = new Float64Array(g.x.length);
    truth.forEach((k) => (j[k] = 10));
    const d = apply(L, j);
    const out = (p: typeof model.mn) => {
      const e = gaussSolve(p, d, 1e-10 * p.values[0]);
      let pk = 0;
      for (let i = 0; i < e.length; i++) if (Math.abs(e[i]) > Math.abs(e[pk])) pk = i;
      const err = Math.min(...truth.map((k) => Math.hypot(g.x[pk] - g.x[k], g.z[pk] - g.z[k]))) * 1000;
      const pkDepth = (0.09 - Math.hypot(g.x[pk], g.z[pk])) * 100;
      return { e, err, pkDepth };
    };
    return { truth, mn: out(model.mn), lo: out(model.lo), trueDepth: (0.09 - Math.hypot(g.x[truth[0]], g.z[truth[0]])) * 100 };
  }, [model, mode, depth, angle, sep]);

  const controls = (
    <>
      <div className="demo-controls">
        <Segmented<Mode> label="Test sources" value={mode} onChange={setMode} options={[{ value: 'one', label: 'One source' }, { value: 'two', label: 'Two sources, 3 cm deep' }]} />
      </div>
      <div className="demo-controls">
        {mode === 'one' ? (
          <>
            <Slider label="Depth below the scalp" value={depth} min={2} max={7} step={0.5} unit="cm" format={(v) => v.toFixed(1)} onChange={setDepth} />
            <Slider label="Angle from the vertex" value={angle} min={-40} max={40} step={5} unit="°" onChange={setAngle} />
          </>
        ) : (
          <Slider label="Separation" value={sep} min={1} max={8} step={0.5} unit="cm" format={(v) => v.toFixed(1)} onChange={setSep} />
        )}
      </div>
    </>
  );
  const code = <CodeBlock title="Minimum norm and LORETA on a slice of the toy head" code={loretaCode(depth, angle)} />;
  if (!model || !res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );
  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem' }}>
        <div>
          <GridMap g={model.g} values={res.mn.e} truth={res.truth} title="Minimum norm" />
          <div className="demo-readout">
            <span>
              peak <b>{Math.round(res.mn.err)}</b> mm from the {mode === 'one' ? 'source' : 'nearest source'}, <b>{fmt(res.mn.pkDepth, 1)}</b> cm deep
            </span>
          </div>
        </div>
        <div>
          <GridMap g={model.g} values={res.lo.e} truth={res.truth} title="LORETA (smoothest, depth-normalized)" />
          <div className="demo-readout">
            <span>
              peak <b>{Math.round(res.lo.err)}</b> mm from the {mode === 'one' ? 'source' : 'nearest source'}, <b>{fmt(res.lo.pkDepth, 1)}</b> cm deep
            </span>
          </div>
        </div>
      </div>
      <p className="demo-note">
        Simulated, noise-free, on a 2D slice of the toy head: {model.g.x.length} radial sources on a 5 mm grid inside the brain, 32 electrodes on the scalp arc. Crosses: the true source{mode === 'one' ? ` (${fmt(res.trueDepth, 1)} cm deep)` : 's'}; circle: the peak of each estimate. Colour: estimated moment relative to each map’s own peak (orange pointing out of the head, blue pointing in).
      </p>
      {code}
    </div>
  );
}
