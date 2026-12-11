/**
 * What source-space density does to an estimate: the same simulated source (an ico-4 vertex)
 * estimated with the ico-4 source space and with its ico-3 subset (a quarter of the sources).
 * Noise-free data, white noise covariance; the leadfield of the true source always comes from
 * the ico-4 model, so with ico-3 the true location is simply not in the source space.
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { useSourceModel } from '../../source/useSourceModel';
import { Segmented, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { ico3ToIco4, pickMontage, pickSources, type Leadfield, type SourceMesh } from '../../../lib/data/sourceModel';
import { makeMinNorm, type LinearInverse } from '../../../lib/dsp/inverse';
import { dispersionTo, median, nearestDistance, peakErrorTo } from '../../../lib/data/sourceSpacing';
import { spacingEffectCode } from './code/sourceSpace';

export type Method = 'sLORETA' | 'dSPM' | 'MNE';
const PRESETS: { v: number; label: string }[] = [
  { v: 1635, label: 'Gyral crown' },
  { v: 1253, label: 'Sulcal wall' },
  { v: 838, label: 'Deep medial' },
];

function column(lf: Leadfield, j: number): Float64Array {
  return Float64Array.from({ length: lf.nChan }, (_, c) => lf.G[c * lf.nSrc + j]);
}

function subsetPos(mesh: SourceMesh, idx: ArrayLike<number>): Float64Array {
  const out = new Float64Array(idx.length * 3);
  for (let i = 0; i < idx.length; i++) for (let k = 0; k < 3; k++) out[3 * i + k] = mesh.pos[3 * idx[i] + k];
  return out;
}

function metrics(inv: LinearInverse, g: Float64Array, pos: ArrayLike<number>, p: ArrayLike<number>) {
  const f = inv.apply(g);
  return { f, ple: peakErrorTo(f, pos, p) * 1000, sd: dispersionTo(f, pos, p) * 1000 };
}

export interface SpacingModel {
  lf4: Leadfield;
  inv4: LinearInverse;
  inv3: LinearInverse;
  pos3: Float64Array;
  sweep: { n: number; ple4: number; ple3: number; sd4: number; sd3: number; near: number };
}

/** Inverse operators for the ico-4 space and its ico-3 subset (64 electrodes, white noise), and a sweep. */
export function spacingModel(mesh: SourceMesh, fixed: Leadfield, method: Method, step = 4): SpacingModel {
  const lf4 = pickMontage(fixed, '64');
  const lf3 = pickSources(lf4, mesh.ico3);
  const n = lf4.nChan;
  const C = new Float64Array(n * n);
  for (let i = 0; i < n; i++) C[i * n + i] = 1;
  const inv4 = makeMinNorm({ G: lf4.G, nChan: n, nSrc: lf4.nSrc }, C, method);
  const inv3 = makeMinNorm({ G: lf3.G, nChan: n, nSrc: lf3.nSrc }, C, method);
  const pos3 = subsetPos(mesh, mesh.ico3);
  const isIco3 = new Uint8Array(mesh.nVertices);
  for (const j of mesh.ico3) isIco3[j] = 1;
  const ple4: number[] = [], ple3: number[] = [], sd4: number[] = [], sd3: number[] = [], near: number[] = [];
  for (let j = 0; j < mesh.nVertices; j += 1) {
    if (isIco3[j] || j % step !== 0) continue; // every step-th ico-4 source that is not an ico-3 source
    const p = mesh.pos.subarray(3 * j, 3 * j + 3);
    const g = column(lf4, j);
    const a = metrics(inv4, g, mesh.pos, p);
    const b = metrics(inv3, g, pos3, p);
    ple4.push(a.ple);
    sd4.push(a.sd);
    ple3.push(b.ple);
    sd3.push(b.sd);
    near.push(nearestDistance(pos3, p) * 1000);
  }
  const sweep = { n: ple4.length, ple4: median(ple4), ple3: median(ple3), sd4: median(sd4), sd3: median(sd3), near: median(near) };
  return { lf4, inv4, inv3, pos3, sweep };
}

/** Estimates of one true source (ico-4 vertex v) with both source spaces. */
export function estimatePair(mesh: SourceMesh, model: SpacingModel, v: number) {
  const p = mesh.pos.subarray(3 * v, 3 * v + 3);
  const g = column(model.lf4, v);
  const a = metrics(model.inv4, g, mesh.pos, p);
  const b = metrics(model.inv3, g, model.pos3, p);
  const norm = (f: Float64Array) => {
    let m = 0;
    for (const x of f) m = Math.max(m, Math.abs(x));
    return Float32Array.from(f, (x) => Math.abs(x) / (m || 1));
  };
  const inIco3 = Array.prototype.indexOf.call(mesh.ico3, v) >= 0;
  return { a, b, map4: norm(a.f), map3: ico3ToIco4(mesh, norm(b.f)), near: nearestDistance(model.pos3, p) * 1000, inIco3 };
}

export default function SSSpacingEffect() {
  const { mesh, fixed } = useSourceModel({ fixed: true });
  const [method, setMethod] = useState<Method>('sLORETA');
  const [v, setV] = useState(1635);

  const model = useMemo(() => (mesh && fixed ? spacingModel(mesh, fixed, method) : null), [mesh, fixed, method]);

  const res = useMemo(() => (mesh && model ? estimatePair(mesh, model, v) : null), [mesh, model, v]);

  const views = useMemo(() => [v < 2562 ? 'lateral-left' : 'lateral-right', v < 2562 ? 'medial-left' : 'medial-right'] as const, [v]);
  const markers = useMemo(() => [{ vertex: v, color: '#111', size: 0.003 }], [v]);

  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0 }}>
        <Segmented label="Method" options={(['sLORETA', 'dSPM', 'MNE'] as Method[]).map((m) => ({ value: m, label: m }))} value={method} onChange={setMethod} />
        <Segmented
          label="True source"
          options={PRESETS.map((p) => ({ value: String(p.v), label: p.label }))}
          value={PRESETS.some((p) => p.v === v) ? String(v) : ''}
          onChange={(s) => setV(Number(s))}
        />
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <div className="demo-sub">ico4 source space (5,124 sources)</div>
          <BrainView mesh={mesh} values={res?.map4 ?? null} colormap="sequential" limits={[0, 1]} threshold={0.3} views={[...views]} columns={2} markers={markers} onPick={setV} colorbar={false} ariaLabel="Estimate with the ico-4 source space" />
          {res && <p className="demo-note">Peak {fmt(res.a.ple, 2)} mm from the true source; spatial dispersion {fmt(res.a.sd, 2)} mm.</p>}
        </div>
        <div>
          <div className="demo-sub">ico3 subset (1,284 sources)</div>
          <BrainView mesh={mesh} values={res?.map3 ?? null} colormap="sequential" limits={[0, 1]} threshold={0.3} views={[...views]} columns={2} markers={markers} onPick={setV} colorbar={{ label: '|estimate| / maximum', format: (x) => x.toFixed(1) }} ariaLabel="Estimate with the ico-3 source space" />
          {res && (
            <p className="demo-note">
              Peak {fmt(res.b.ple, 2)} mm from the true source{res.inIco3 ? ' (an ico-3 source itself)' : `, whose nearest ico-3 neighbour is ${fmt(res.near, 2)} mm away`}; spatial dispersion {fmt(res.b.sd, 2)} mm.
            </p>
          )}
        </div>
      </div>
      {model && (
        <p className="demo-note">
          Over {model.sweep.n} true sources that are not in ico3 (every fourth ico-4 source), {method}: median peak error {fmt(model.sweep.ple4, 2)} mm with ico4 and {fmt(model.sweep.ple3, 2)} mm with ico3 (median distance to the nearest ico-3 source {fmt(model.sweep.near, 2)} mm); median spatial dispersion {fmt(model.sweep.sd4, 2)} and {fmt(model.sweep.sd3, 2)} mm. Click the cortex to choose another true source.
        </p>
      )}
      <CodeBlock code={spacingEffectCode({ method, vertex: v })} />
    </div>
  );
}
