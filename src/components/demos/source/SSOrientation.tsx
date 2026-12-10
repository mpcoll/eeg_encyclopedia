/**
 * One location, many orientations: the free-orientation leadfield gives three maps per location
 * (x, y, z); any orientation is a weighted sum of them. The fixed-orientation model keeps only the
 * map of the dipole normal to the cortex.
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import ScalpMap from '../../source/ScalpMap';
import { useSourceModel } from '../../source/useSourceModel';
import { Segmented, Slider, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { leadfieldColumn, pickMontage, vertexPlace, type SourceMesh } from '../../../lib/data/sourceModel';
import { orientationCode } from './code/sourceSpace';

type V3 = [number, number, number];
const Q = 10;

function nearestIco3(mesh: SourceMesh, v: number): number {
  let best = 0;
  let bd = Infinity;
  mesh.ico3.forEach((u, k) => {
    const d = (mesh.pos[3 * u] - mesh.pos[3 * v]) ** 2 + (mesh.pos[3 * u + 1] - mesh.pos[3 * v + 1]) ** 2 + (mesh.pos[3 * u + 2] - mesh.pos[3 * v + 2]) ** 2;
    if (d < bd) {
      bd = d;
      best = k;
    }
  });
  return best;
}

export function tangentBasis(n: V3): [V3, V3] {
  // t1: horizontal direction in the tangent plane (perpendicular to n and to the vertical), t2 = n × t1
  let t1: V3 = [n[1] * 1 - n[2] * 0, n[2] * 0 - n[0] * 1, 0]; // n × z
  let l = Math.hypot(...t1);
  if (l < 1e-6) {
    t1 = [0, n[2], -n[1]]; // n × x
    l = Math.hypot(...t1);
  }
  t1 = t1.map((a) => a / l) as V3;
  const t2: V3 = [n[1] * t1[2] - n[2] * t1[1], n[2] * t1[0] - n[0] * t1[2], n[0] * t1[1] - n[1] * t1[0]];
  return [t1, t2];
}

function corr(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < a.length; i++) {
    sab += a[i] * b[i];
    saa += a[i] * a[i];
    sbb += b[i] * b[i];
  }
  return sab / Math.sqrt(saa * sbb);
}

export default function SSOrientation() {
  const { mesh, free } = useSourceModel({ free: true });
  const [k, setK] = useState<number | null>(null);
  const [tilt, setTilt] = useState(90);
  const [az, setAz] = useState(0);
  const lf = useMemo(() => (free ? pickMontage(free, '64') : null), [free]);
  const presets = useMemo(() => (mesh ? { crown: nearestIco3(mesh, 1635), wall: nearestIco3(mesh, 1253) } : null), [mesh]);
  const src = k ?? presets?.crown ?? 0;
  const res = useMemo(() => {
    if (!mesh || !lf) return null;
    const v = mesh.ico3[src];
    const n: V3 = [mesh.normals[3 * v], mesh.normals[3 * v + 1], mesh.normals[3 * v + 2]];
    const [t1, t2] = tangentBasis(n);
    const th = (tilt * Math.PI) / 180;
    const ph = (az * Math.PI) / 180;
    const o = [0, 1, 2].map((i) => Math.cos(th) * n[i] + Math.sin(th) * (Math.cos(ph) * t1[i] + Math.sin(ph) * t2[i])) as V3;
    const fixedMap = leadfieldColumn(lf, src, n).map((x) => x * Q);
    const map = leadfieldColumn(lf, src, o).map((x) => x * Q);
    const nrm = (a: Float64Array) => Math.sqrt(a.reduce((s, x) => s + x * x, 0));
    const p = [mesh.pial[3 * v], mesh.pial[3 * v + 1], mesh.pial[3 * v + 2]] as V3;
    return { v, n, o, p, fixedMap, map, r: corr(fixedMap, map), ratio: nrm(map) / nrm(fixedMap) };
  }, [mesh, lf, src, tilt, az]);
  const vmax = useMemo(() => (res ? Math.max(...res.fixedMap.map(Math.abs), ...res.map.map(Math.abs)) : 1), [res]);
  const markers = useMemo(
    () =>
      res
        ? [
            { pos: res.p, kind: 'arrow' as const, dir: res.n, color: 'var(--fig-muted)', size: 0.02 },
            { pos: res.p, kind: 'arrow' as const, dir: res.o, color: 'var(--fig-pos)', size: 0.024 },
          ]
        : [],
    [res],
  );
  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0 }}>
        <Segmented
          label="Example source"
          options={[
            { value: 'crown', label: 'Gyral crown' },
            { value: 'wall', label: 'Sulcal wall' },
          ]}
          value={presets ? (presets.crown === src ? 'crown' : presets.wall === src ? 'wall' : ('' as 'crown')) : 'crown'}
          onChange={(p) => presets && setK(presets[p])}
        />
        <Slider label="Tilt away from the cortical normal" value={tilt} min={0} max={90} step={5} format={(x) => `${x}°`} onChange={setTilt} />
        <Slider label="Direction of the tilt (around the normal)" value={az} min={0} max={345} step={15} format={(x) => `${x}°`} onChange={setAz} />
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))' }}>
        <div>
          <p className="demo-panel-title">Location (grey: normal; orange: chosen dipole)</p>
          <BrainView mesh={mesh} views={['lateral-left']} onPick={(v) => mesh && setK(nearestIco3(mesh, v))} markers={markers} ariaLabel="Template cortex with the dipole orientation" />
        </div>
        <div>
          <p className="demo-panel-title">Normal to the cortex (the fixed model)</p>
          {mesh && lf && res && <ScalpMap mesh={mesh} channels={lf.channels} values={res.fixedMap} vmax={vmax} unit="µV" />}
        </div>
        <div>
          <p className="demo-panel-title">Chosen orientation</p>
          {mesh && lf && res && <ScalpMap mesh={mesh} channels={lf.channels} values={res.map} vmax={vmax} unit="µV" />}
        </div>
      </div>
      {res && mesh && (
        <p className="demo-note">
          {vertexPlace(mesh, res.v)}, {Q} nA·m. The chosen map correlates r = {fmt(res.r, 2)} with the fixed one and is {fmt(res.ratio, 2)} × as strong. A free-orientation model must estimate three amplitudes here; the fixed model, one.
        </p>
      )}
      <CodeBlock code={orientationCode({ k: src, tilt, az })} />
    </div>
  );
}
