/**
 * Leadfield norms across the cortex: how strongly each source (unit dipole, fixed orientation)
 * reaches the electrodes. Superficial sources dominate; deep and medial ones are weaker.
 */
import { useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { useSourceModel } from '../../source/useSourceModel';
import { Segmented, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { MONTAGE_LABELS, nearestElectrodeDistance, pickMontage, type MontageName } from '../../../lib/data/sourceModel';
import { columnNorms } from './SSLeadfieldExplorer';
import { depthCode } from './code/sourceSpace';

export default function SSDepthBias() {
  const { mesh, fixed } = useSourceModel({ fixed: true });
  const [montage, setMontage] = useState<MontageName>('64');
  const res = useMemo(() => {
    if (!mesh || !fixed) return null;
    const lf = pickMontage(fixed, montage);
    const n = columnNorms(lf);
    const sorted = Float64Array.from(n).sort();
    const med = sorted[Math.floor(n.length / 2)];
    const rel = Float32Array.from(n, (x) => x / med);
    const dist = Float64Array.from({ length: mesh.nVertices }, (_, v) => nearestElectrodeDistance(mesh, v, lf.channels) * 1000);
    const q = (p: number) => sorted[Math.floor(p * (n.length - 1))] / med;
    // correlation of log norm with distance
    let mx = 0, my = 0;
    for (let v = 0; v < n.length; v++) {
      mx += Math.log(n[v]);
      my += dist[v];
    }
    mx /= n.length;
    my /= n.length;
    let sxy = 0, sxx = 0, syy = 0;
    for (let v = 0; v < n.length; v++) {
      const a = Math.log(n[v]) - mx;
      const b = dist[v] - my;
      sxy += a * b;
      sxx += a * a;
      syy += b * b;
    }
    return { rel, dist, p10: q(0.1), p90: q(0.9), min: sorted[0] / med, max: sorted[n.length - 1] / med, r: sxy / Math.sqrt(sxx * syy) };
  }, [mesh, fixed, montage]);

  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0 }}>
        <Segmented label="Electrodes" options={(['19', '32', '64', 'all'] as MontageName[]).map((m) => ({ value: m, label: MONTAGE_LABELS[m].split(' (')[0] }))} value={montage} onChange={setMontage} />
      </div>
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <BrainView
            mesh={mesh}
            values={res?.rel ?? null}
            colormap="sequential"
            limits={[0.4, 1.6]}
            views={['lateral-left', 'medial-left', 'ventral']}
            columns={2}
            colorbar={{ label: 'Norm / median', format: (v) => v.toFixed(1) }}
            ariaLabel="Leadfield norm of every cortical source"
          />
        </div>
        <div>
          {res && <Scatter x={res.dist} y={res.rel} />}
          {res && (
            <p className="demo-note">
              Eight sources in ten lie within {fmt(res.p10, 2)}–{fmt(res.p90, 2)} × the median; the extremes are {fmt(res.min, 2)} and {fmt(res.max, 2)}. The log-norm correlates r = {fmt(res.r, 2)} with the distance to the nearest electrode.
            </p>
          )}
        </div>
      </div>
      <CodeBlock code={depthCode({ montage })} />
    </div>
  );
}

function Scatter({ x, y }: { x: ArrayLike<number>; y: ArrayLike<number> }) {
  const W = 360;
  const H = 260;
  const m = { l: 44, r: 10, t: 12, b: 38 };
  const x0 = 10, x1 = 90, y0 = 0, y1 = 2;
  const sx = (v: number) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
  const sy = (v: number) => H - m.b - ((Math.min(v, y1) - y0) / (y1 - y0)) * (H - m.t - m.b);
  const pts: string[] = [];
  for (let i = 0; i < x.length; i += 2) pts.push(`M${sx(x[i]).toFixed(1)},${sy(y[i]).toFixed(1)}h0.01`);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Leadfield norm against distance to the nearest electrode">
      <path d={pts.join('')} stroke="var(--accent)" strokeWidth={2.4} strokeLinecap="round" opacity={0.35} />
      <line x1={m.l} x2={W - m.r} y1={sy(1)} y2={sy(1)} stroke="var(--border)" strokeDasharray="3 3" />
      <line className="axis" x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} />
      <line className="axis" x1={m.l} x2={m.l} y1={m.t} y2={H - m.b} />
      {[10, 30, 50, 70, 90].map((t) => (
        <text key={t} className="tick" x={sx(t)} y={H - m.b + 14} textAnchor="middle">{t}</text>
      ))}
      {[0, 0.5, 1, 1.5, 2].map((t) => (
        <text key={t} className="tick" x={m.l - 6} y={sy(t) + 4} textAnchor="end">{t}</text>
      ))}
      <text className="label" x={(m.l + W - m.r) / 2} y={H - 6} textAnchor="middle">Distance to the nearest electrode (mm)</text>
      <text className="label" transform={`translate(12,${(m.t + H - m.b) / 2}) rotate(-90)`} textAnchor="middle">Norm / median</text>
    </svg>
  );
}
