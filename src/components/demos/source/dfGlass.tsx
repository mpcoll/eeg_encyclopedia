/**
 * Glass-brain display for dipole fits: three orthogonal projections (from the left, from behind,
 * from above) of the fsaverage cortex as a silhouette, optional maximum-intensity projections of a
 * goodness-of-fit volume (10 mm grid), dipoles as arrows and true sources as rings. SVG with the
 * silhouette rendered once into bitmap masks, so the colours follow the theme (--fig-* tokens).
 */
import { useEffect, useMemo, useState } from 'react';
import type { SourceMesh } from '../../../lib/data/sourceModel';
import type { VolumeLeadfield } from '../../../lib/data/sourceVolume';
import { viridis } from '../../../lib/dsp/colormaps';

export type Vec3 = [number, number, number];

export interface GlassDipole {
  pos: Vec3;
  /** Moment direction (unit); omit for a point. */
  dir?: Vec3;
  color?: string;
  label?: string;
  /** Arrow length in m (default 18 mm). */
  length?: number;
}

export interface GlassTruth {
  pos: Vec3;
  label?: string;
  color?: string;
}

type ViewKey = 'sagittal' | 'coronal' | 'axial';
// Each view: which MRI axes go to screen x and y (screen y up = +), and the projection axis.
const VIEWS: Record<ViewKey, { h: 0 | 1 | 2; hs: 1 | -1; v: 0 | 1 | 2; d: 0 | 1 | 2; title: string; hl: [string, string] }> = {
  sagittal: { h: 1, hs: -1, v: 2, d: 0, title: 'From the left', hl: ['A', 'P'] },
  coronal: { h: 0, hs: 1, v: 2, d: 1, title: 'From behind', hl: ['L', 'R'] },
  axial: { h: 0, hs: 1, v: 1, d: 2, title: 'From above', hl: ['L', 'R'] },
};
const ORDER: ViewKey[] = ['sagittal', 'coronal', 'axial'];
const HALF = 0.085; // m: half-width of each panel
const PX = 150; // bitmap resolution per panel

interface Masks {
  fill: Record<ViewKey, string>;
  shade: Record<ViewKey, string>;
}

const maskCache = new WeakMap<SourceMesh, Masks>();

/** Silhouette (white = brain) and sulcal shading masks for each view, as PNG data URLs. */
function makeMasks(mesh: SourceMesh): Masks {
  const cached = maskCache.get(mesh);
  if (cached) return cached;
  const fill = {} as Record<ViewKey, string>;
  const shade = {} as Record<ViewKey, string>;
  for (const key of ORDER) {
    const V = VIEWS[key];
    const toPx = (p: Float32Array, i: number): [number, number, number] => [
      ((V.hs * p[3 * i + V.h] + HALF) / (2 * HALF)) * PX,
      ((HALF - p[3 * i + V.v]) / (2 * HALF)) * PX,
      p[3 * i + V.d],
    ];
    const P = mesh.pial;
    const nT = mesh.tris.length / 3;
    const tris = Array.from({ length: nT }, (_, t) => t);
    // painter's order along the viewing direction (sagittal: from −x; coronal: from −y; axial: from +z)
    const sign = key === 'axial' ? 1 : -1;
    const depth = new Float32Array(nT);
    for (let t = 0; t < nT; t++) {
      let s = 0;
      for (let k = 0; k < 3; k++) s += P[3 * mesh.tris[3 * t + k] + V.d];
      depth[t] = sign * s;
    }
    tris.sort((a, b) => depth[a] - depth[b]);
    for (const kind of ['fill', 'shade'] as const) {
      const cv = document.createElement('canvas');
      cv.width = PX * 2;
      cv.height = PX * 2;
      const ctx = cv.getContext('2d')!;
      ctx.scale(2, 2);
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, PX, PX);
      for (const t of tris) {
        const a = toPx(P, mesh.tris[3 * t]);
        const b = toPx(P, mesh.tris[3 * t + 1]);
        const c = toPx(P, mesh.tris[3 * t + 2]);
        let g = 255;
        if (kind === 'shade') {
          const s = (mesh.sulc[mesh.tris[3 * t]] + mesh.sulc[mesh.tris[3 * t + 1]] + mesh.sulc[mesh.tris[3 * t + 2]]) / 3;
          g = Math.round(255 * Math.max(0, Math.min(1, 0.5 + s / 12)));
        }
        ctx.fillStyle = `rgb(${g},${g},${g})`;
        ctx.strokeStyle = ctx.fillStyle;
        ctx.lineWidth = 0.6;
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.lineTo(c[0], c[1]);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
      (kind === 'fill' ? fill : shade)[key] = cv.toDataURL('image/png');
    }
  }
  const out = { fill, shade };
  maskCache.set(mesh, out);
  return out;
}

export interface GlassBrainProps {
  mesh: SourceMesh | null;
  vol?: VolumeLeadfield | null;
  /** One value per volume grid point (e.g. GOF); projected as maxima. */
  values?: ArrayLike<number> | null;
  /** Colour range for values; cells below lo are not drawn. */
  range?: [number, number];
  valueLabel?: string;
  formatValue?: (v: number) => string;
  dipoles?: GlassDipole[];
  truth?: GlassTruth[];
  /** Extra points (e.g. bootstrap fits), small dots. */
  cloud?: { pos: Vec3; color?: string }[];
  ariaLabel?: string;
}

export default function GlassBrain(props: GlassBrainProps) {
  const { mesh } = props;
  const [masks, setMasks] = useState<Masks | null>(null);
  const uid = useMemo(() => `gb${Math.random().toString(36).slice(2, 8)}`, []);
  useEffect(() => {
    if (mesh) setMasks(makeMasks(mesh));
  }, [mesh]);

  const cells = useMemo(() => {
    const { vol, values, range } = props;
    if (!vol || !values || !range) return null;
    const out = {} as Record<ViewKey, { x: number; y: number; v: number }[]>;
    const { origin, spacing, shape } = vol.grid;
    for (const key of ORDER) {
      const V = VIEWS[key];
      const best = new Map<number, number>();
      for (let p = 0; p < vol.nPts; p++) {
        const v = values[p];
        if (!(v >= range[0])) continue;
        const a = vol.ijk[3 * p + V.h];
        const b = vol.ijk[3 * p + V.v];
        const id = a * 1000 + b;
        if (!best.has(id) || best.get(id)! < v) best.set(id, v);
      }
      out[key] = [...best.entries()].map(([id, v]) => {
        const a = Math.floor(id / 1000);
        const b = id % 1000;
        return { x: origin[V.h] + a * spacing, y: origin[V.v] + b * spacing, v };
      });
      void shape;
    }
    return out;
  }, [props.vol, props.values, props.range]);

  const W = 100;
  const sx = (key: ViewKey, p: ArrayLike<number>) => ((VIEWS[key].hs * p[VIEWS[key].h] + HALF) / (2 * HALF)) * W;
  const sy = (key: ViewKey, p: ArrayLike<number>) => ((HALF - p[VIEWS[key].v]) / (2 * HALF)) * W;
  const range = props.range ?? [0, 1];
  const col = (v: number) => {
    const i = Math.max(0, Math.min(255, Math.round(((v - range[0]) / (range[1] - range[0] || 1)) * 255)));
    return `rgb(${viridis[3 * i]},${viridis[3 * i + 1]},${viridis[3 * i + 2]})`;
  };
  const cellPx = props.vol ? (props.vol.grid.spacing / (2 * HALF)) * W : 0;
  const fmt = props.formatValue ?? ((v: number) => v.toFixed(2));

  return (
    <figure className="glassbrain" aria-label={props.ariaLabel ?? 'Dipoles shown on three projections of the brain'} style={{ margin: 0 }}>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: '0.4rem' }}>
        {ORDER.map((key) => {
          const V = VIEWS[key];
          return (
            <svg key={key} viewBox={`0 0 ${W} ${W + 9}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label={V.title}>
              <defs>
                {masks && (
                  <>
                    <mask id={`${uid}-${key}-f`} maskUnits="userSpaceOnUse" x={0} y={0} width={W} height={W}>
                      <image href={masks.fill[key]} x={0} y={0} width={W} height={W} />
                    </mask>
                    <mask id={`${uid}-${key}-s`} maskUnits="userSpaceOnUse" x={0} y={0} width={W} height={W}>
                      <image href={masks.shade[key]} x={0} y={0} width={W} height={W} />
                    </mask>
                  </>
                )}
              </defs>
              {masks ? (
                <>
                  <rect x={0} y={0} width={W} height={W} fill="var(--fig-brain-gray)" mask={`url(#${uid}-${key}-f)`} />
                  <rect x={0} y={0} width={W} height={W} fill="var(--fig-ink)" opacity={0.16} mask={`url(#${uid}-${key}-s)`} />
                </>
              ) : (
                <text x={W / 2} y={W / 2} textAnchor="middle" fontSize={5} fill="var(--fig-muted)">Loading…</text>
              )}
              {cells?.[key].map((c, i) => (
                <rect
                  key={i}
                  x={sx(key, key === 'sagittal' ? [0, c.x, c.y] : key === 'coronal' ? [c.x, 0, c.y] : [c.x, c.y, 0]) - cellPx / 2}
                  y={sy(key, key === 'sagittal' ? [0, c.x, c.y] : key === 'coronal' ? [c.x, 0, c.y] : [c.x, c.y, 0]) - cellPx / 2}
                  width={cellPx}
                  height={cellPx}
                  fill={col(c.v)}
                  opacity={0.78}
                />
              ))}
              {props.cloud?.map((c, i) => (
                <circle key={`c${i}`} cx={sx(key, c.pos)} cy={sy(key, c.pos)} r={0.9} fill={c.color ?? 'var(--fig-neg)'} opacity={0.55} />
              ))}
              {props.truth?.map((t, i) => (
                <g key={`t${i}`}>
                  <circle cx={sx(key, t.pos)} cy={sy(key, t.pos)} r={3} fill="none" stroke={t.color ?? 'var(--fig-ink)'} strokeWidth={0.9} strokeDasharray="1.6 1" />
                </g>
              ))}
              {props.dipoles?.map((d, i) => {
                const x = sx(key, d.pos);
                const y = sy(key, d.pos);
                const L = ((d.length ?? 0.018) / (2 * HALF)) * W;
                const c = d.color ?? 'var(--fig-pos)';
                if (!d.dir) return <circle key={`d${i}`} cx={x} cy={y} r={1.8} fill={c} />;
                const dx = V.hs * d.dir[V.h];
                const dy = -d.dir[V.v];
                const x2 = x + dx * L;
                const y2 = y + dy * L;
                const n = Math.hypot(dx, dy);
                // In-plane length shrinks when the moment points along the line of sight.
                const ux = n > 1e-6 ? dx / n : 0;
                const uy = n > 1e-6 ? dy / n : 0;
                const hl = Math.min(2.6, 0.9 * n * L);
                const head = `${x2},${y2} ${x2 - ux * hl - uy * hl * 0.55},${y2 - uy * hl + ux * hl * 0.55} ${x2 - ux * hl + uy * hl * 0.55},${y2 - uy * hl - ux * hl * 0.55}`;
                return (
                  <g key={`d${i}`}>
                    <line x1={x} y1={y} x2={x2} y2={y2} stroke={c} strokeWidth={1.1} />
                    {n > 0.15 && <polygon points={head} fill={c} />}
                    <circle cx={x} cy={y} r={1.6} fill={c} stroke="var(--bg)" strokeWidth={0.4} />
                  </g>
                );
              })}
              <text x={2} y={W + 6.5} fontSize={5} fill="var(--fig-muted)">{V.title}</text>
              <text x={2} y={7} fontSize={5} fill="var(--fig-muted)">{V.hl[0]}</text>
              <text x={W - 2} y={7} fontSize={5} fill="var(--fig-muted)" textAnchor="end">{V.hl[1]}</text>
            </svg>
          );
        })}
      </div>
      {cells && (
        <div className="demo-note" style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
          <span>{props.valueLabel ?? 'Value'} (maximum along the line of sight):</span>
          <span>{fmt(range[0])}</span>
          <span aria-hidden="true" style={{ display: 'inline-block', width: 90, height: 9, background: `linear-gradient(to right, ${[0, 0.25, 0.5, 0.75, 1].map((f) => col(range[0] + f * (range[1] - range[0]))).join(',')})` }} />
          <span>{fmt(range[1])}</span>
        </div>
      )}
    </figure>
  );
}
