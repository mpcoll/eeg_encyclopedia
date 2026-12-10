/**
 * Click a source on the template cortex and see its column of the leadfield: the scalp map of a
 * 10 nA·m dipole pointing out of the cortex, for a chosen montage (average reference).
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import ScalpMap from '../../source/ScalpMap';
import { useSourceModel } from '../../source/useSourceModel';
import { Segmented, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { MONTAGE_LABELS, labelVertices, nearestElectrodeDistance, pickMontage, radialCosine, vertexPlace, type MontageName, type SourceMesh, type Leadfield } from '../../../lib/data/sourceModel';
import { leadfieldCode } from './code/sourceSpace';

const Q = 10; // nA·m

type Preset = 'radial' | 'tangential' | 'deep';

/** Example sources chosen from the template (left hemisphere). */
export function presetVertices(mesh: SourceMesh, lf: Leadfield): Record<Preset, number> {
  const norms = columnNorms(lf);
  const names = lf.channels;
  let radial = -1;
  let tangential = -1;
  for (let v = 0; v < mesh.nLh; v++) {
    const c = Math.abs(radialCosine(mesh, v));
    if (c > 0.95 && mesh.sulc[v] < -0.5 && (radial < 0 || norms[v] > norms[radial])) radial = v;
    if (c < 0.1 && mesh.sulc[v] > 0.3 && nearestElectrodeDistance(mesh, v, names) < 0.03 && (tangential < 0 || norms[v] > norms[tangential])) tangential = v;
  }
  const ph = labelVertices(mesh, 'parahippocampal', 'lh');
  const deep = ph.reduce((b, v) => (norms[v] < norms[b] ? v : b), ph[0]);
  return { radial, tangential, deep };
}

export function columnNorms(lf: Leadfield): Float64Array {
  const out = new Float64Array(lf.nSrc);
  for (let c = 0; c < lf.nChan; c++) for (let j = 0; j < lf.nSrc; j++) out[j] += lf.G[c * lf.nSrc + j] ** 2;
  return out.map(Math.sqrt);
}

export default function SSLeadfieldExplorer() {
  const { mesh, fixed } = useSourceModel({ fixed: true });
  const [montage, setMontage] = useState<MontageName>('64');
  const [v, setV] = useState<number | null>(null);
  const lf = useMemo(() => (fixed ? pickMontage(fixed, montage) : null), [fixed, montage]);
  const presets = useMemo(() => (mesh && fixed ? presetVertices(mesh, pickMontage(fixed, '64')) : null), [mesh, fixed]);
  const vertex = v ?? presets?.radial ?? 0;
  const norms = useMemo(() => (lf ? columnNorms(lf) : null), [lf]);
  const median = useMemo(() => (norms ? Float64Array.from(norms).sort()[Math.floor(norms.length / 2)] : 1), [norms]);
  const col = useMemo(() => {
    if (!lf) return null;
    return Float64Array.from({ length: lf.nChan }, (_, c) => lf.G[c * lf.nSrc + vertex] * Q);
  }, [lf, vertex]);
  const markers = useMemo(() => {
    if (!mesh) return [];
    const n: [number, number, number] = [mesh.normals[3 * vertex], mesh.normals[3 * vertex + 1], mesh.normals[3 * vertex + 2]];
    const p: [number, number, number] = [mesh.pial[3 * vertex], mesh.pial[3 * vertex + 1], mesh.pial[3 * vertex + 2]];
    return [{ pos: p, kind: 'arrow' as const, dir: n, color: 'var(--fig-pos)', size: 0.02 }];
  }, [mesh, vertex]);

  const info = useMemo(() => {
    if (!mesh || !lf || !col || !norms) return null;
    const cos = radialCosine(mesh, vertex);
    const ang = (Math.acos(Math.min(1, Math.abs(cos))) * 180) / Math.PI;
    let peak = 0;
    let peakCh = '';
    col.forEach((x, i) => {
      if (Math.abs(x) > Math.abs(peak)) {
        peak = x;
        peakCh = lf.channels[i];
      }
    });
    return { place: vertexPlace(mesh, vertex), dist: nearestElectrodeDistance(mesh, vertex, lf.channels) * 1000, ang, rel: norms[vertex] / median, peak, peakCh };
  }, [mesh, lf, col, norms, vertex, median]);

  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0 }}>
        <Segmented
          label="Example source"
          options={[
            { value: 'radial', label: 'Gyral crown' },
            { value: 'tangential', label: 'Sulcal wall' },
            { value: 'deep', label: 'Deep (medial temporal)' },
          ]}
          value={(presets && (Object.keys(presets) as Preset[]).find((k) => presets[k] === vertex)) || ('' as Preset)}
          onChange={(p) => presets && setV(presets[p])}
        />
        <Segmented label="Electrodes" options={(['19', '32', '64', 'all'] as MontageName[]).map((m) => ({ value: m, label: MONTAGE_LABELS[m].split(' (')[0] }))} value={montage} onChange={setMontage} />
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <p className="demo-panel-title">The source (arrow: its fixed orientation)</p>
          <BrainView mesh={mesh} views={['lateral-left', 'medial-left']} columns={1} onPick={setV} markers={markers} ariaLabel="Template cortex; click to choose a source" />
        </div>
        <div>
          <p className="demo-panel-title">Its leadfield column: the scalp map of {Q} nA·m</p>
          {mesh && lf && col ? <ScalpMap mesh={mesh} channels={lf.channels} values={col} unit="µV" /> : <p className="demo-note">Loading…</p>}
          {info && (
            <ul className="demo-note" style={{ paddingLeft: '1.1rem', marginTop: '0.4rem' }}>
              <li>Location: {info.place} (vertex {vertex}).</li>
              <li>Orientation {Math.round(info.ang)}° from radial ({info.ang < 30 ? 'mostly radial' : info.ang > 60 ? 'mostly tangential' : 'oblique'}); nearest electrode {Math.round(info.dist)} mm away.</li>
              <li>
                Largest value {fmt(info.peak, 2)} µV at {info.peakCh}; column norm {fmt(info.rel, 2)} × the median source.
              </li>
            </ul>
          )}
        </div>
      </div>
      <CodeBlock code={leadfieldCode({ montage, vertex })} />
    </div>
  );
}
