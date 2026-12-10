/**
 * Click a source on the cortex and see its leadfield column (the scalp map of a 10 nA·m dipole
 * pointing out of the cortex) with the 64-electrode montage, average reference.
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import ScalpMap from '../../source/ScalpMap';
import { loadLeadfieldFixed, loadSourceMesh, pickMontage, type Leadfield, type SourceMesh } from '../../../lib/data/sourceModel';

export default function SSLeadfieldExplorer() {
  const [mesh, setMesh] = useState<SourceMesh | null>(null);
  const [lf, setLf] = useState<Leadfield | null>(null);
  const [v, setV] = useState(1500);
  useEffect(() => {
    Promise.all([loadSourceMesh(), loadLeadfieldFixed()]).then(([m, l]) => {
      setMesh(m);
      setLf(pickMontage(l, '64'));
    });
  }, []);
  const col = useMemo(() => {
    if (!lf) return null;
    const out = new Float64Array(lf.nChan);
    for (let c = 0; c < lf.nChan; c++) out[c] = lf.G[c * lf.nSrc + v] * 10;
    return out;
  }, [lf, v]);
  const markers = useMemo(() => [{ vertex: v, color: 'var(--fig-accent)', label: 'source' }], [v]);
  return (
    <div className="demo-pair">
      <BrainView mesh={mesh} views={['lateral-left', 'dorsal']} columns={1} onPick={setV} markers={markers} />
      {mesh && lf && col && <ScalpMap mesh={mesh} channels={lf.channels} values={col} unit="µV" />}
    </div>
  );
}
