/**
 * EEG and MEG maps of one dipole under the vertex, as its depth and orientation change: EEG sees
 * radial and tangential sources and falls off slowly with depth; MEG (sphere model) is blind to the
 * radial component, falls off faster with depth and is less spread out.
 */
import { useEffect, useMemo, useState } from 'react';
import { Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import HeadMap from './HeadMap';
import HeadSection from './wsHeadSection';
import { MONTAGE64 } from './montage64';
import { eegMaps, halfMaxArea, maxAbs, megMaps, toImage } from './wsMaps';
import { depthOriCode } from './code/whatEegSees';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';

const Q = 10e-9;
const ELECTRODES = MONTAGE64.map((e) => ({ u: e.u, name: e.name }));

export default function WSDepthOrientation() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [depth, setDepth] = useState(2);
  const [ori, setOri] = useState(90);

  const res = useMemo(() => {
    if (!ready) return null;
    const t = (ori * Math.PI) / 180;
    const pos: Vec3 = [0, 0, 0.09 - depth / 100];
    const q: Vec3 = [Q * Math.sin(t), 0, Q * Math.cos(t)];
    const e = eegMaps(pos, q);
    const m = megMaps(pos, q);
    const eMax = maxAbs(e.px);
    const mMax = maxAbs(m.px);
    const megSilent = mMax * 1e15 < 0.05;
    return {
      eImg: toImage(e.px.map((v) => v * 1e6)),
      mImg: toImage(m.px.map((v) => v * 1e15)),
      eMax: eMax * 1e6,
      mMax: mMax * 1e15,
      eSens: maxAbs(e.elec) * 1e6,
      mSens: maxAbs(m.elec) * 1e15,
      eArea: halfMaxArea(e.px),
      mArea: megSilent ? 0 : halfMaxArea(m.px),
      megSilent,
    };
  }, [ready, depth, ori]);

  const t = (ori * Math.PI) / 180;
  const controls = (
    <div className="demo-controls">
      <Slider label="Depth below the scalp" value={depth} min={1.4} max={6} step={0.1} format={(v) => v.toFixed(1)} unit="cm" onChange={setDepth} />
      <Slider label="Orientation (0° = radial, 90° = tangential)" value={ori} min={0} max={90} step={5} format={(v) => `${v}°`} onChange={setOri} />
    </div>
  );
  const code = <CodeBlock code={depthOriCode({ depth, ori })} />;

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <div className="demo-panel-title">The source</div>
          <HeadSection width={360} view={{ x0: -0.1, x1: 0.1, z0: -0.01, z1: 0.1 }} arrows={[{ x: 0, z: 0.09 - depth / 100, dx: Math.sin(t), dz: Math.cos(t), label: '10 nA·m' }]} />
          <p className="demo-note" style={{ marginTop: 0 }}>
            Vertical slice through the head model: scalp, skull (darkest), CSF and brain. The dipole lies under the vertex and tilts towards the right.
          </p>
        </div>
        <div>
          {res ? (
            <>
              <div className="demo-readout">
                <span>
                  EEG: up to <b>{fmt(res.eMax, 2)}</b> µV
                </span>
                <span>
                  half-max area <b>{Math.round(res.eArea)}</b> cm²
                </span>
              </div>
              <div className="demo-readout">
                <span>
                  MEG: {res.megSilent ? <b>no field outside the head</b> : (<>up to <b>{fmt(res.mMax, 3)}</b> fT</>)}
                </span>
                {!res.megSilent && (
                  <span>
                    half-max area <b>{Math.round(res.mArea)}</b> cm²
                  </span>
                )}
              </div>
              <p className="demo-note">
                Half-max area: the part of the scalp where the map is at least half its peak value, a measure of how far one point source is spread out. Peak at the 66
                sensors: EEG {fmt(res.eSens, 2)} µV, MEG {fmt(res.mSens, 3)} fT.
              </p>
            </>
          ) : (
            <p className="demo-readout">Computing…</p>
          )}
        </div>
      </div>
      {res && (
        <div className="demo-pair">
          <HeadMap values={res.eImg} vmax={Math.max(res.eMax, 1e-6)} unit="µV" electrodes={ELECTRODES} title="EEG (average reference)" />
          <HeadMap values={res.mImg} vmax={res.megSilent ? 1 : res.mMax} unit="fT" electrodes={ELECTRODES} title="MEG (radial field, 2 cm above the scalp)" />
        </div>
      )}
      {code}
    </div>
  );
}
