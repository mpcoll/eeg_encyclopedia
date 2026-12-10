import { useEffect, useMemo, useState } from 'react';
import BrainView, { HeadView } from '../../source/BrainView';
import { loadSourceMesh, labelVertices, DEFAULT_MONTAGES, type SourceMesh } from '../../../lib/data/sourceModel';
export default function ZZ() {
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  useEffect(() => { loadSourceMesh().then(setMesh); }, []);
  const vals = useMemo(() => mesh ? Float32Array.from({ length: mesh.nVertices }, (_, v) => mesh.pos[3 * v + 1] * 50) : null, [mesh]);
  const hl = useMemo(() => mesh ? [{ vertices: labelVertices(mesh, 'fusiform'), color: 'var(--fig-accent)' }] : undefined, [mesh]);
  const mk = useMemo(() => [{ pos: [-0.04, -0.02, 0.03] as [number, number, number], kind: 'arrow' as const, dir: [0, 0, 1] as [number, number, number], color: 'var(--fig-pos)', label: 'dipole' }, { vertex: 100, label: 'v100' }], []);
  const el = useMemo(() => ({ names: DEFAULT_MONTAGES['64'], labels: ['Cz', 'Oz', 'Fpz', 'T7'] }), []);
  return (<div>
    <BrainView mesh={mesh} values={vals} surface="inflated" threshold={0.5} views={['lateral-left', 'medial-left', 'ventral', 'posterior']} columns={2} highlights={hl} colorbar={{ unit: 'a.u.', label: 'y' }} />
    <BrainView mesh={mesh} atlas views={['dorsal', 'anterior']} markers={mk} />
    <HeadView mesh={mesh} electrodes={el} views={['lateral-left', 'anterior']} />
  </div>);
}
