/**
 * Cross-section of the spherical head model used on the "What EEG can and cannot see" page: the
 * vertical plane through the vertex (x to the right, z up), with the four shells of
 * mne.make_sphere_model(head_radius=0.09) and optional dipoles, points and a coloured cortical layer.
 */
import type { ReactNode } from 'react';

export const SHELL_RADII = [0.081, 0.0828, 0.0873, 0.09];
const SHELL_STYLE = [
  { name: 'brain', opacity: 0.16 },
  { name: 'CSF', opacity: 0.05 },
  { name: 'skull', opacity: 0.32 },
  { name: 'scalp', opacity: 0.1 },
];

export interface SectionArrow {
  /** Position (m) in the x-z plane. */
  x: number;
  z: number;
  /** Direction (unit vector) in the x-z plane. */
  dx: number;
  dz: number;
  color?: string;
  label?: string;
}

export default function HeadSection(props: {
  /** Visible region (m). */
  view?: { x0: number; x1: number; z0: number; z1: number };
  width?: number;
  arrows?: SectionArrow[];
  dots?: { x: number; z: number; color: string; r?: number }[];
  /** A layer on a circle of radius `radius`, drawn as coloured segments (angle from the vertex, rad). */
  layer?: { radius: number; segments: { th0: number; th1: number; color: string; opacity: number }[] };
  /** Arrow length in screen pixels. */
  arrowLength?: number;
  title?: string;
  children?: ReactNode;
}) {
  const view = props.view ?? { x0: -0.1, x1: 0.1, z0: -0.02, z1: 0.1 };
  const W = props.width ?? 360;
  const scale = W / (view.x1 - view.x0);
  const top = props.title ? 20 : 0;
  const H = Math.round((view.z1 - view.z0) * scale) + top;
  const sx = (x: number) => (x - view.x0) * scale;
  const sz = (z: number) => top + (view.z1 - z) * scale;
  const clipId = `hs-${Math.round(scale * 1000)}-${W}-${H}`;
  const L = props.arrowLength ?? 26;
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={props.title ?? 'Cross-section of the head model'}>
      {props.title && <text x={6} y={14} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{props.title}</text>}
      <defs>
        <clipPath id={clipId}>
          <rect x={0} y={top} width={W} height={H - top} />
        </clipPath>
      </defs>
      <g clipPath={`url(#${clipId})`}>
        {[...SHELL_RADII].reverse().map((r, i) => {
          const s = SHELL_STYLE[SHELL_RADII.length - 1 - i];
          return (
            <g key={s.name}>
              <circle cx={sx(0)} cy={sz(0)} r={r * scale} fill="var(--bg-elev)" />
              <circle cx={sx(0)} cy={sz(0)} r={r * scale} fill="var(--text-muted)" fillOpacity={s.opacity} stroke="var(--border)" strokeWidth={0.8} />
            </g>
          );
        })}
        {props.layer?.segments.map((s, i) => {
          const r = props.layer!.radius * scale;
          const p0 = [sx(0) + r * Math.sin(s.th0), sz(0) - r * Math.cos(s.th0)];
          const p1 = [sx(0) + r * Math.sin(s.th1), sz(0) - r * Math.cos(s.th1)];
          return <path key={i} d={`M${p0[0]},${p0[1]} A${r},${r} 0 0 ${s.th1 > s.th0 ? 1 : 0} ${p1[0]},${p1[1]}`} stroke={s.color} strokeOpacity={s.opacity} strokeWidth={5} fill="none" />;
        })}
        {props.dots?.map((d, i) => (
          <circle key={`d${i}`} cx={sx(d.x)} cy={sz(d.z)} r={d.r ?? 2.2} fill={d.color} fillOpacity={0.75} />
        ))}
        {props.arrows?.map((a, i) => {
          const x0 = sx(a.x);
          const y0 = sz(a.z);
          const x1 = x0 + a.dx * L;
          const y1 = y0 - a.dz * L;
          const ang = Math.atan2(y1 - y0, x1 - x0);
          const h = 7;
          const c = a.color ?? 'var(--c-pitfall)';
          return (
            <g key={`a${i}`}>
              <line x1={x0 - a.dx * L * 0.25} y1={y0 + a.dz * L * 0.25} x2={x1} y2={y1} stroke={c} strokeWidth={2.4} />
              <path d={`M${x1},${y1} L${x1 - h * Math.cos(ang - 0.45)},${y1 - h * Math.sin(ang - 0.45)} L${x1 - h * Math.cos(ang + 0.45)},${y1 - h * Math.sin(ang + 0.45)} Z`} fill={c} />
              <circle cx={x0} cy={y0} r={3} fill={c} />
              {a.label && <text x={x0 + 8} y={y0 + 14} className="tick" style={{ fill: c, fontWeight: 600 }}>{a.label}</text>}
            </g>
          );
        })}
        {props.children}
      </g>
    </svg>
  );
}
