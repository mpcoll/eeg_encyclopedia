/**
 * BEM mesh resolution: the EEG leadfield of each ico-3 source computed with a 3-layer BEM meshed
 * at ico-3 (1,280 triangles per surface) compared with the ico-4 BEM (5,120) that MNE ships for
 * fsaverage. Data: public/data/src_bem_res.json (data/scripts/make_source_options_data.py).
 */
import { useEffect, useMemo, useState } from 'react';
import BrainView from '../../source/BrainView';
import { useSourceModel } from '../../source/useSourceModel';
import { Segmented, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import { ico3ToIco4, nearestIco3 } from '../../../lib/data/sourceModel';
import { bemResolutionCode } from './code/headModels';

interface BemRes {
  rdm: number[];
  mag: number[];
  dist_mm: number[];
  summary: { rdm_median: number; rdm_p95: number; rdm_max: number; mag_median: number; mag_p5: number; mag_p95: number; corr_rdm_dist: number };
  timing: Record<string, { solution_s: number; forward_s: number; matrix: number[] }>;
}

let bemP: Promise<BemRes> | null = null;
function loadBemRes(): Promise<BemRes> {
  const base = import.meta.env.BASE_URL.replace(/\/$/, '');
  bemP ??= fetch(`${base}/data/src_bem_res.json`).then((r) => {
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
  });
  return bemP;
}

type Metric = 'rdm' | 'mag';

export default function HMBemResolution() {
  const { mesh } = useSourceModel();
  const [data, setData] = useState<BemRes | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [metric, setMetric] = useState<Metric>('rdm');
  const [k, setK] = useState<number | null>(null);
  useEffect(() => {
    let live = true;
    loadBemRes().then((d) => live && setData(d), (e) => live && setError(String(e)));
    return () => {
      live = false;
    };
  }, []);

  const values = useMemo(() => {
    if (!mesh || !data) return null;
    const v = metric === 'rdm' ? data.rdm : data.mag.map((m) => 1 - m);
    return ico3ToIco4(mesh, v);
  }, [mesh, data, metric]);
  const sel = k ?? (data ? data.rdm.indexOf(Math.max(...data.rdm)) : 0);
  const markers = useMemo(() => (mesh && data ? [{ vertex: mesh.ico3[sel], color: '#111', size: 0.003 }] : []), [mesh, data, sel]);
  const onPick = (vertex: number) => mesh && setK(nearestIco3(mesh, vertex));

  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0 }}>
        <Segmented
          label="Difference shown"
          options={[
            { value: 'rdm', label: 'Shape (RDM)' },
            { value: 'mag', label: 'Strength (1 − ratio)' },
          ]}
          value={metric}
          onChange={setMetric}
        />
      </div>
      {error && <p className="demo-note">Could not load the comparison ({error}).</p>}
      <div className="demo-pair" style={{ marginTop: '0.8rem', alignItems: 'start' }}>
        <div>
          <BrainView
            mesh={mesh}
            values={values}
            colormap="sequential"
            limits={[0, 0.1]}
            views={['lateral-left', 'lateral-right', 'medial-left', 'ventral']}
            columns={2}
            markers={markers}
            onPick={onPick}
            colorbar={{ label: metric === 'rdm' ? 'RDM, ico3 vs ico4 BEM' : '1 − magnitude ratio', format: (x) => x.toFixed(2) }}
            ariaLabel="Difference between the leadfields of an ico-3 and an ico-4 BEM at each source"
          />
        </div>
        <div>
          {data && <Scatter x={data.dist_mm} y={metric === 'rdm' ? data.rdm : data.mag} metric={metric} sel={sel} />}
          {data && (
            <p className="demo-note">
              Selected source: {fmt(data.dist_mm[sel], 2)} mm from the inner skull; RDM {fmt(data.rdm[sel], 2)}, magnitude ratio {fmt(data.mag[sel], 2)}. Over all 1,284 sources: median RDM {fmt(data.summary.rdm_median, 2)} (95th percentile {fmt(data.summary.rdm_p95, 2)}, maximum {fmt(data.summary.rdm_max, 2)}), median magnitude ratio {fmt(data.summary.mag_median, 2)}; RDM correlates r = {fmt(data.summary.corr_rdm_dist, 2)} with the distance to the inner skull.
            </p>
          )}
        </div>
      </div>
      <CodeBlock code={bemResolutionCode()} />
    </div>
  );
}

function Scatter({ x, y, metric, sel }: { x: number[]; y: number[]; metric: Metric; sel: number }) {
  const W = 360, H = 260;
  const m = { l: 48, r: 10, t: 12, b: 38 };
  const x0 = 0, x1 = 60;
  const [y0, y1] = metric === 'rdm' ? [0, 0.2] : [0.8, 1.0];
  const sx = (v: number) => m.l + ((Math.min(v, x1) - x0) / (x1 - x0)) * (W - m.l - m.r);
  const sy = (v: number) => H - m.b - ((Math.max(y0, Math.min(v, y1)) - y0) / (y1 - y0)) * (H - m.t - m.b);
  const d = x.map((xi, i) => `M${sx(xi).toFixed(1)},${sy(y[i]).toFixed(1)}h0.01`).join('');
  const yt = metric === 'rdm' ? [0, 0.05, 0.1, 0.15, 0.2] : [0.8, 0.85, 0.9, 0.95, 1];
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Leadfield difference against the distance from the source to the inner skull">
      <path d={d} stroke="var(--accent)" strokeWidth={2.4} strokeLinecap="round" opacity={0.35} />
      <circle cx={sx(x[sel])} cy={sy(y[sel])} r={4.5} fill="none" stroke="var(--text)" strokeWidth={1.5} />
      <line className="axis" x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} />
      <line className="axis" x1={m.l} x2={m.l} y1={m.t} y2={H - m.b} />
      {[0, 10, 20, 30, 40, 50, 60].map((t) => (
        <text key={t} className="tick" x={sx(t)} y={H - m.b + 14} textAnchor="middle">{t}</text>
      ))}
      {yt.map((t) => (
        <text key={t} className="tick" x={m.l - 6} y={sy(t) + 4} textAnchor="end">{t}</text>
      ))}
      <text className="label" x={(m.l + W - m.r) / 2} y={H - 6} textAnchor="middle">Distance to the inner skull (mm)</text>
      <text className="label" transform={`translate(12,${(m.t + H - m.b) / 2}) rotate(-90)`} textAnchor="middle">{metric === 'rdm' ? 'RDM' : 'Magnitude ratio (ico3 / ico4)'}</text>
    </svg>
  );
}
