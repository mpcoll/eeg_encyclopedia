/**
 * One current dipole in a spherical head and the scalp map it produces. Position (angle from the vertex in
 * the coronal plane, depth below the scalp), orientation (tilt from radial, toward left-right or
 * front-back), head model (four-shell vs homogeneous sphere) and EEG reference. Potentials are computed
 * as in MNE-Python (src/lib/dsp/sphereEEG.ts).
 */
import { useEffect, useMemo, useState } from 'react';
import { FOUR_SHELL, HOMOGENEOUS, HEAD_RADIUS, spherePotential, type Vec3 } from '../../../lib/dsp/sphereEEG';
import { Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadMap, { gridPoints } from './HeadMap';
import { MONTAGE64 } from './montage64';
import { dipoleCode, type RefChoice } from './code/neuralOrigins';

const Q = 10e-9; // 10 nA·m
const LABELS = new Set(['Fpz', 'Fz', 'Cz', 'Pz', 'Oz', 'C3', 'C4', 'T7', 'T8']);
type Model = 'four' | 'homog';
type Dir = 'lr' | 'fb';

export function dipoleGeometry(angleDeg: number, depthCm: number, tiltDeg: number, dir: Dir) {
  const a = (angleDeg * Math.PI) / 180;
  const t = (tiltDeg * Math.PI) / 180;
  const r = HEAD_RADIUS - depthCm / 100;
  const radial: Vec3 = [Math.sin(a), 0, Math.cos(a)];
  const tangent: Vec3 = dir === 'lr' ? [Math.cos(a), 0, -Math.sin(a)] : [0, 1, 0];
  const ori: Vec3 = [0, 1, 2].map((i) => Math.cos(t) * radial[i] + Math.sin(t) * tangent[i]) as Vec3;
  const pos: Vec3 = [r * radial[0], 0, r * radial[2]];
  return { pos, ori };
}

const PRESETS: { label: string; angle: number; depth: number; tilt: number; dir: Dir }[] = [
  { label: 'Crown of a gyrus', angle: -35, depth: 1.5, tilt: 0, dir: 'lr' },
  { label: 'Wall of a sulcus', angle: -35, depth: 2, tilt: 90, dir: 'fb' },
  { label: 'Deep source', angle: 0, depth: 5, tilt: 0, dir: 'lr' },
];

function CrossSection(props: { pos: Vec3; ori: Vec3; model: Model }) {
  const { pos, ori, model } = props;
  const W = 260;
  const H = 230;
  const cx = W / 2;
  const cy = 122;
  const s = 100 / HEAD_RADIUS; // px per m
  const shells =
    model === 'four'
      ? [
          { r: 0.09, label: 'scalp', fill: 'var(--bg-elev)' },
          { r: 0.0873, label: 'skull', fill: 'var(--border)' },
          { r: 0.0828, label: 'CSF', fill: 'var(--bg)' },
          { r: 0.081, label: 'brain', fill: 'var(--bg-elev)' },
        ]
      : [{ r: 0.09, label: 'homogeneous', fill: 'var(--bg-elev)' }];
  const px = cx + pos[0] * s;
  const py = cy - pos[2] * s;
  const L = 30;
  const ax = px + ori[0] * L;
  const ay = py - ori[2] * L;
  const outOfPlane = ori[1];
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Coronal cross-section with the dipole">
      <text x={8} y={14} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>Coronal slice, seen from behind</text>
      {shells.map((sh) => (
        <circle key={sh.label} cx={cx} cy={cy} r={sh.r * s} fill={sh.fill} stroke="var(--text-muted)" strokeWidth={0.8} />
      ))}
      <text x={cx - 100} y={cy + 4} className="tick" textAnchor="end">L</text>
      <text x={cx + 100} y={cy + 4} className="tick">R</text>
      {model === 'four' && <text x={cx + 70} y={cy - 78} className="tick">skull</text>}
      <defs>
        <marker id="no-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="var(--c-pitfall)" />
        </marker>
      </defs>
      {Math.hypot(ori[0], ori[2]) > 0.05 && (
        <line x1={px} y1={py} x2={ax} y2={ay} stroke="var(--c-pitfall)" strokeWidth={2.5} markerEnd="url(#no-arrow)" />
      )}
      <circle cx={px} cy={py} r={4} fill="var(--c-pitfall)" />
      {Math.abs(outOfPlane) > 0.05 && (
        <g>
          <circle cx={px} cy={py} r={9} fill="none" stroke="var(--c-pitfall)" strokeWidth={1.5} />
          <text x={px + 12} y={py + 16} className="tick">{outOfPlane > 0 ? '⊙ toward the front' : '⊗ toward the back'}</text>
        </g>
      )}
    </svg>
  );
}

export default function NODipoleMap() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [angle, setAngle] = useState(-35);
  const [depth, setDepth] = useState(1.5);
  const [tilt, setTilt] = useState(0);
  const [dir, setDir] = useState<Dir>('lr');
  const [model, setModel] = useState<Model>('four');
  const [ref, setRef] = useState<RefChoice>('inf');

  const grid = useMemo(() => (ready ? gridPoints() : []), [ready]);
  const { pos, ori } = dipoleGeometry(angle, depth, tilt, dir);

  const res = useMemo(() => {
    if (!ready) return null;
    const berg = model === 'four' ? FOUR_SHELL : HOMOGENEOUS;
    const q: Vec3 = [ori[0] * Q, ori[1] * Q, ori[2] * Q];
    const elec = MONTAGE64.map((e) => e.u.map((c) => c * HEAD_RADIUS) as Vec3);
    const ve = spherePotential(pos, q, elec, berg);
    const idx = (n: string) => MONTAGE64.findIndex((e) => e.name === n);
    const refVal = ref === 'inf' ? 0 : ref === 'avg' ? ve.reduce((a, b) => a + b, 0) / ve.length : ve[idx(ref === 'cz' ? 'Cz' : 'TP9')];
    const inside = grid.map((g) => (g ? (g.map((c) => c * HEAD_RADIUS) as Vec3) : ([0, 0, HEAD_RADIUS] as Vec3)));
    const vg = spherePotential(pos, q, inside, berg);
    const values = new Float64Array(grid.length);
    let vmax = 0;
    grid.forEach((g, i) => {
      values[i] = g ? (vg[i] - refVal) * 1e6 : NaN;
      if (g) vmax = Math.max(vmax, Math.abs(values[i]));
    });
    const veRef = Array.from(ve, (v) => (v - refVal) * 1e6);
    let iMax = 0;
    let iMin = 0;
    veRef.forEach((v, i) => {
      if (v > veRef[iMax]) iMax = i;
      if (v < veRef[iMin]) iMin = i;
    });
    return { values, vmax, veRef, iMax, iMin };
  }, [ready, grid, pos[0], pos[2], ori[0], ori[1], ori[2], model, ref]);

  const refName = ref === 'cz' ? 'Cz' : ref === 'tp9' ? 'TP9' : '';
  const electrodes = MONTAGE64.map((e) => ({ u: e.u, name: e.name, label: LABELS.has(e.name), highlight: e.name === refName }));
  const code = (
    <CodeBlock code={dipoleCode({ pos, ori, model, ref })} title="MNE-Python equivalent of the current settings" />
  );

  return (
    <div>
      <div className="demo-row" style={{ marginBottom: '0.6rem' }}>
        <div>
          <div className="demo-sub">Presets</div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
            {PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                className="demo-button"
                onClick={() => {
                  setAngle(p.angle);
                  setDepth(p.depth);
                  setTilt(p.tilt);
                  setDir(p.dir);
                }}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="demo-controls">
        <Slider label="Position (left – right of the vertex)" value={angle} min={-70} max={70} step={5} format={(v) => (v === 0 ? 'vertex' : `${Math.abs(v)}° ${v < 0 ? 'left' : 'right'}`)} onChange={setAngle} />
        <Slider label="Depth below the scalp" value={depth} min={1.2} max={6} step={0.1} format={(v) => v.toFixed(1)} unit="cm" onChange={setDepth} />
        <Slider label="Tilt from radial" value={tilt} min={0} max={180} step={5} format={(v) => (v === 0 ? '0° (radial, outward)' : v === 90 ? '90° (tangential)' : v === 180 ? '180° (radial, inward)' : `${v}°`)} onChange={setTilt} />
      </div>
      <div className="demo-row" style={{ marginTop: '0.4rem' }}>
        <Segmented<Dir> label="Tilt toward" value={dir} onChange={setDir} options={[{ value: 'lr', label: 'Left – right' }, { value: 'fb', label: 'Front – back' }]} />
        <Segmented<Model> label="Head model" value={model} onChange={setModel} options={[{ value: 'four', label: 'With skull (4 shells)' }, { value: 'homog', label: 'No skull (homogeneous)' }]} />
      </div>
      <div className="demo-row" style={{ marginTop: '0.4rem' }}>
        <Segmented<RefChoice>
          label="Reference"
          value={ref}
          onChange={setRef}
          options={[
            { value: 'inf', label: 'Infinity (model)' },
            { value: 'cz', label: 'Cz' },
            { value: 'tp9', label: 'Left mastoid (TP9)' },
            { value: 'avg', label: 'Average' },
          ]}
        />
      </div>
      {res ? (
        <>
          <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'center' }}>
            <CrossSection pos={pos} ori={ori} model={model} />
            <HeadMap values={res.values} vmax={Number(res.vmax.toPrecision(2)) || 1} unit="µV" electrodes={electrodes} title="Scalp potential" />
          </div>
          <div className="demo-readout">
            <span>
              most positive electrode <b>{MONTAGE64[res.iMax].name}</b> <b>{res.veRef[res.iMax] >= 0 ? '+' : ''}{fmt(res.veRef[res.iMax], 2)}</b> µV
            </span>
            <span>
              most negative <b>{MONTAGE64[res.iMin].name}</b> <b>{fmt(res.veRef[res.iMin], 2)}</b> µV
            </span>
            <span>
              range across electrodes <b>{fmt(res.veRef[res.iMax] - res.veRef[res.iMin], 2)}</b> µV
            </span>
          </div>
          <p className="demo-note">
            A 10 nA·m current dipole (about 0.2 cm² of cortex at 0.5 nA·m per mm²). Potentials at the 64 electrodes of a 10-10 cap plus TP9/TP10,
            computed as in MNE-Python for concentric spheres (brain, CSF, skull, scalp: 0.33, 1.0, 0.004 and 0.33 S/m) or for a homogeneous sphere. The
            colour scale adapts to each map; compare the numbers. The red arrow points from the negative to the positive pole of the dipole (the direction of
            the current inside the cortex).
          </p>
        </>
      ) : (
        <p className="demo-readout">Computing…</p>
      )}
      {code}
    </div>
  );
}
