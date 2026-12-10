/**
 * The inverse problem: a deep radial dipole and a layer of radial dipoles just under the skull give
 * the same EEG. The exact equivalent layer is computed with the multi-shell Legendre series
 * (sphereSeries.ts); its scalp map is then computed independently, as a sum of several thousand
 * dipoles with the Berg-Scherg/MNE formula, so the match is a real check. A uniform layer over the
 * whole cortex adds nothing to the scalp potential (a closed field).
 */
import { useEffect, useMemo, useState } from 'react';
import { Checkbox, LinePlot, Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadMap from './HeadMap';
import HeadSection from './wsHeadSection';
import { MONTAGE64 } from './montage64';
import { ELEC_U, eegMaps, mapGrid, maxAbs, toImage } from './wsMaps';
import { sameMapCode } from './code/whatEegSees';
import { FOUR_SHELL, HEAD_RADIUS, spherePotential, type Vec3 } from '../../../lib/dsp/sphereEEG';
import { capHalfAngle, equivalentLayerDensity, radialCapPotential } from '../../../lib/dsp/sphereSeries';

const Q = 10e-9;
/** Radius of the superficial layer: 1.4 cm below the scalp. */
const RC = 0.076;
const ELECTRODES = MONTAGE64.map((e) => ({ u: e.u, name: e.name }));
type Alt = 'layer' | 'patch';

/** Scalp potential at angles `thetas` of an axisymmetric layer with density rho(θ'), as a sum of discrete dipoles. */
function layerScalp(rhoAt: (th: number) => number, thMax: number, thetas: number[]): Float64Array {
  const nT = 90;
  const dth = thMax / nT;
  const el: Vec3[] = thetas.map((t) => [HEAD_RADIUS * Math.sin(t), 0, HEAD_RADIUS * Math.cos(t)]);
  const out = new Float64Array(thetas.length);
  for (let i = 0; i < nT; i++) {
    const th = (i + 0.5) * dth;
    const rho = rhoAt(th);
    if (rho === 0) continue;
    const na = Math.max(8, Math.round((2 * Math.PI * Math.sin(th)) / dth));
    const dA = RC * RC * Math.sin(th) * dth * ((2 * Math.PI) / na);
    for (let j = 0; j < na; j++) {
      const ph = ((j + 0.5) * 2 * Math.PI) / na;
      const u: Vec3 = [Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th)];
      const v = spherePotential([u[0] * RC, u[1] * RC, u[2] * RC], [u[0] * rho * dA, u[1] * rho * dA, u[2] * rho * dA], el, FOUR_SHELL);
      for (let k = 0; k < out.length; k++) out[k] += v[k];
    }
  }
  return out;
}

/** Linear interpolation of a profile sampled at equally spaced angles 0…thMax. */
function interp(profile: Float64Array, thMax: number, th: number): number {
  const x = (th / thMax) * (profile.length - 1);
  const i = Math.min(profile.length - 2, Math.max(0, Math.floor(x)));
  const f = x - i;
  return profile[i] * (1 - f) + profile[i + 1] * f;
}

const avgRef = (v: Float64Array) => {
  const m = v.reduce((a, b) => a + b, 0) / v.length;
  return v.map((x) => x - m);
};

function compare(a: Float64Array, b: Float64Array) {
  let ab = 0;
  let aa = 0;
  let bb = 0;
  let dd = 0;
  for (let i = 0; i < a.length; i++) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
    dd += (a[i] - b[i]) ** 2;
  }
  return { r: ab / Math.sqrt(aa * bb), diff: Math.sqrt(dd / aa) };
}

export default function WSSameMap() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [depth, setDepth] = useState(4);
  const [alt, setAlt] = useState<Alt>('layer');
  const [uniform, setUniform] = useState(false);

  const res = useMemo(() => {
    if (!ready) return null;
    const rq = 0.09 - depth / 100;
    const deep = eegMaps([0, 0, rq], [0, 0, Q]);
    const g = mapGrid();
    const elecTh = ELEC_U.map((u) => Math.acos(u[2]));
    const pxTh = g.u.map((u) => Math.acos(Math.max(-1, Math.min(1, u[2]))));
    const thMaxMap = Math.max(...pxTh, ...elecTh);
    const prof = Array.from({ length: 121 }, (_, i) => (i / 120) * thMaxMap);
    // Density profile of the alternative (A·m/m²) over the whole cortical sphere
    const rhoTh = Array.from({ length: 181 }, (_, i) => (i / 180) * Math.PI);
    let rho: Float64Array;
    let shift = 0;
    let patch: { area: number; density: number; th0: number } | null = null;
    if (alt === 'layer') {
      rho = equivalentLayerDensity(rq, RC, Q, rhoTh);
      const min = Math.min(...rho);
      shift = uniform ? Math.max(0, -min) : 0;
      rho = rho.map((v) => v + shift);
    } else {
      // Best uniform patch: scan areas, closed-form scaling, fitted at the electrodes (average reference)
      const pts = elecTh.map((t) => ({ r: HEAD_RADIUS, theta: t }));
      let best = { err: Infinity, area: 0, c: 0 };
      for (let area = 2; area <= 300; area *= 1.03) {
        const b = avgRef(radialCapPotential(RC, capHalfAngle(RC, area * 1e-4), 1, pts, undefined, 300));
        let ab = 0;
        let bb = 0;
        for (let i = 0; i < b.length; i++) {
          ab += deep.elec[i] * b[i];
          bb += b[i] * b[i];
        }
        const c = ab / bb;
        let err = 0;
        for (let i = 0; i < b.length; i++) err += (deep.elec[i] - c * b[i]) ** 2;
        if (err < best.err) best = { err, area, c };
      }
      const th0 = capHalfAngle(RC, best.area * 1e-4);
      patch = { area: best.area, density: best.c, th0 };
      shift = uniform ? best.c : 0;
      rho = Float64Array.from(rhoTh, (t) => (t <= th0 ? best.c : 0) + shift);
    }
    const rhoAt = (th: number) => interp(rho, Math.PI, th);
    // Independent check: discrete dipoles (Berg-Scherg/MNE formula), over the whole cortical sphere
    const all = [...prof, ...elecTh];
    const scalp = layerScalp(rhoAt, Math.PI, all);
    const profV = scalp.slice(0, prof.length);
    const elecV = avgRef(scalp.slice(prof.length));
    const meanE = scalp.slice(prof.length).reduce((a, b) => a + b, 0) / elecTh.length;
    const altPx = Float64Array.from(pxTh, (t) => interp(profV, thMaxMap, t) - meanE);
    const cmp = compare(deep.elec, elecV);
    const vmax = Math.max(maxAbs(deep.px), maxAbs(altPx)) * 1e6;
    return {
      deepImg: toImage(deep.px.map((v) => v * 1e6)),
      altImg: toImage(altPx.map((v) => v * 1e6)),
      vmax,
      cmp,
      rhoTh,
      rho,
      shift,
      patch,
    };
  }, [ready, depth, alt, uniform]);

  const controls = (
    <>
    <div className="demo-controls">
      <Slider label="Depth of the single dipole" value={depth} min={2.5} max={6} step={0.1} format={(v) => v.toFixed(1)} unit="cm" onChange={setDepth} />
      <Checkbox label="Add a uniform layer over the whole cortex" checked={uniform} onChange={setUniform} />
    </div>
    <div className="demo-controls">
      <Segmented<Alt>
        label="Superficial alternative"
        value={alt}
        onChange={setAlt}
        options={[
          { value: 'layer', label: 'Exact equivalent layer' },
          { value: 'patch', label: 'Best uniform patch' },
        ]}
      />
    </div>
    </>
  );
  const code = <CodeBlock code={sameMapCode({ depth, area: res?.patch?.area ?? 76 })} note="This code checks the best uniform patch with MNE. The exact equivalent layer is computed with a Legendre series of the four-shell model (src/lib/dsp/sphereSeries.ts)." />;
  if (!res)
    return (
      <div>
        {controls}
        <p className="demo-readout">Computing…</p>
        {code}
      </div>
    );

  const pAm = (v: number) => v * 1e6; // A·m/m² → pA·m/mm²
  const peak = Math.max(...res.rho.map((v) => Math.abs(v)));
  const segs = Array.from({ length: 90 }, (_, i) => {
    const th0 = (i / 90) * Math.PI;
    const th1 = ((i + 1) / 90) * Math.PI;
    const v = res.rho[Math.round(((th0 + th1) / 2 / Math.PI) * 180)];
    return { th0, th1, color: v >= 0 ? 'var(--c-pitfall)' : 'var(--accent)', opacity: Math.min(1, Math.abs(v) / (peak || 1)) };
  });
  const segsBoth = [...segs, ...segs.map((s) => ({ ...s, th0: -s.th0, th1: -s.th1 }))];
  const rq = 0.09 - depth / 100;

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <div className="demo-panel-title">Two sources</div>
          <HeadSection width={360} view={{ x0: -0.1, x1: 0.1, z0: -0.1, z1: 0.1 }} arrowLength={20} arrows={[{ x: 0, z: rq, dx: 0, dz: 1, label: '10 nA·m', color: 'var(--text)' }]} layer={{ radius: RC, segments: segsBoth }} />
          <p className="demo-note" style={{ marginTop: 0 }}>
            Black arrow: the single deep dipole. Coloured ring: the layer of radial dipoles 1.4 cm below the scalp (orange pointing out, blue pointing in; stronger colour, higher density).
          </p>
        </div>
        <div>
          <LinePlot
            x={res.rhoTh.map((t) => t * RC * 100)}
            series={[{ y: Array.from(res.rho, pAm), color: 'var(--c-pitfall)' }]}
            xLabel="Distance along the cortex from the vertex (cm)"
            yLabel="pA·m per mm²"
            height={210}
            width={400}
            title="Density of the superficial layer"
          />
          <div className="demo-readout">
            <span>
              map correlation <b>{res.cmp.r.toFixed(4)}</b>
            </span>
            <span>
              difference <b>{fmt(res.cmp.diff * 100, 2)}</b>% of the map
            </span>
          </div>
          <p className="demo-note">
            {res.patch
              ? `Best uniform patch: ${Math.round(res.patch.area)} cm² at ${fmt(pAm(res.patch.density), 2)} pA·m/mm², ${fmt(res.patch.density * res.patch.area * 1e-4 * 1e9, 3)} nA·m in total.`
              : `Peak density ${fmt(pAm(peak), 2)} pA·m/mm², spread over the whole cortex.`}
            {res.shift > 0 && ` The uniform layer adds ${fmt(pAm(res.shift), 2)} pA·m/mm² everywhere.`} Comparison at the 66 electrodes, average reference.
          </p>
        </div>
      </div>
      <div className="demo-pair">
        <HeadMap values={res.deepImg} vmax={res.vmax} unit="µV" electrodes={ELECTRODES} title={`One dipole, ${depth.toFixed(1)} cm deep`} />
        <HeadMap values={res.altImg} vmax={res.vmax} unit="µV" electrodes={ELECTRODES} title={res.patch ? 'Uniform patch, 1.4 cm deep' : 'Equivalent layer, 1.4 cm deep'} />
      </div>
      {code}
    </div>
  );
}
