/**
 * One source, five head models: the scalp map of the same cortical dipole computed with a
 * three-shell sphere and with three-layer BEMs of fsaverage whose brain-to-skull conductivity
 * ratio is 15, 25, 50 or 80.
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import ScalpMap from '../../source/ScalpMap';
import { useSourceModel } from '../../source/useSourceModel';
import { Segmented, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { nearestIco3, vertexPlace, type HeadModelName } from '../../../lib/data/sourceModel';
import { useHeadModels } from './useHeadModels';
import { modelMapsCode } from './code/headModels';

const ORDER: { k: HeadModelName; label: string }[] = [
  { k: 'sphere', label: 'Sphere (1:50)' },
  { k: 'bem15', label: 'BEM 1:15' },
  { k: 'bem25', label: 'BEM 1:25' },
  { k: 'bem50', label: 'BEM 1:50' },
  { k: 'bem80', label: 'BEM 1:80' },
];
type Preset = 'crown' | 'wall' | 'deep';
const PRESET_V: Record<Preset, number> = { crown: 1635, wall: 1253, deep: 838 };
const Q = 10;

export function columnOf(G: Float64Array, nChan: number, nSrc: number, k: number): Float64Array {
  return Float64Array.from({ length: nChan }, (_, c) => G[c * nSrc + k]);
}

export function corr(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  return ab / Math.sqrt(aa * bb);
}

export const norm = (a: ArrayLike<number>) => Math.sqrt(Array.from(a).reduce((s, x) => s + x * x, 0));

export default function HMModelMaps() {
  const { mesh } = useSourceModel();
  const { hm } = useHeadModels();
  const [k, setK] = useState<number | null>(null);
  const presets = useMemo(() => (mesh ? (Object.fromEntries(Object.entries(PRESET_V).map(([p, v]) => [p, nearestIco3(mesh, v)])) as Record<Preset, number>) : null), [mesh]);
  const src = k ?? presets?.crown ?? 0;
  const res = useMemo(() => {
    if (!hm) return null;
    const maps = Object.fromEntries(ORDER.map(({ k: m }) => [m, columnOf(hm.G[m], hm.nChan, hm.nSrc, src).map((x) => x * Q)])) as Record<HeadModelName, Float64Array>;
    const ref = maps.bem25;
    const stats = ORDER.map(({ k: m, label }) => {
      const a = maps[m];
      let peak = 0, ch = '';
      a.forEach((x, i) => {
        if (Math.abs(x) > Math.abs(peak)) {
          peak = x;
          ch = hm.channels[i];
        }
      });
      return { m, label, r: corr(a, ref), ratio: norm(a) / norm(ref), peak, ch };
    });
    const vmax = Math.max(...ORDER.flatMap(({ k: m }) => Array.from(maps[m], Math.abs)));
    return { maps, stats, vmax };
  }, [hm, src]);
  const v = mesh ? mesh.ico3[src] : 0;
  const markers = useMemo(() => (mesh ? [{ vertex: v, color: 'var(--fig-pos)', size: 0.0035 }] : []), [mesh, v]);
  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0 }}>
        <Segmented
          label="Example source"
          options={[
            { value: 'crown', label: 'Gyral crown' },
            { value: 'wall', label: 'Sulcal wall' },
            { value: 'deep', label: 'Deep (medial temporal)' },
          ]}
          value={(presets && (Object.keys(presets) as Preset[]).find((p) => presets[p] === src)) || ('' as Preset)}
          onChange={(p) => presets && setK(presets[p])}
        />
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <p className="demo-panel-title">The source (click to move it)</p>
          <BrainView mesh={mesh} views={['lateral-left', 'medial-left']} columns={1} markers={markers} onPick={(u) => mesh && setK(nearestIco3(mesh, u))} ariaLabel="Template cortex; click to choose a source" />
        </div>
        <div>
          {res && mesh && hm ? (
            <>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: '0.4rem' }}>
                {ORDER.map(({ k: m, label }) => (
                  <div key={m}>
                    <p className="demo-panel-title" style={{ margin: 0, fontSize: '0.85rem' }}>{label}</p>
                    <ScalpMap mesh={mesh} channels={hm.channels} values={res.maps[m]} vmax={res.vmax} unit="µV" />
                  </div>
                ))}
              </div>
              <table className="demo-table" style={{ marginTop: '0.4rem', fontSize: '0.85rem' }}>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Peak (µV)</th>
                    <th>× BEM 1:25</th>
                    <th>r with BEM 1:25</th>
                  </tr>
                </thead>
                <tbody>
                  {res.stats.map((s) => (
                    <tr key={s.m}>
                      <td>{s.label}</td>
                      <td>
                        {fmt(s.peak, 2)} at {s.ch}
                      </td>
                      <td>{fmt(s.ratio, 2)}</td>
                      <td>{fmt(s.r, 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : (
            <p className="demo-note">Loading…</p>
          )}
        </div>
      </div>
      {mesh && <p className="demo-note">{vertexPlace(mesh, v)}, {Q} nA·m, 64 electrodes, average reference. Maps share one colour scale.</p>}
      <CodeBlock code={modelMapsCode({ k: src })} />
    </div>
  );
}
