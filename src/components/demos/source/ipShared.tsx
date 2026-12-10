/**
 * Drawing helpers for the toy head of the "The inverse problem" page: a cross-section through the
 * vertex with MNE's four spherical shells, an arc of radial sources 2 cm below the scalp (or a grid
 * of sources inside the brain) and electrodes on the scalp.
 */
import type { ReactNode } from 'react';
import { CORTEX_RADIUS, SCALP_RADIUS, SOURCE_DEG, electrodeDeg } from '../../../lib/dsp/toyInverse';

const SHELLS = [
  { r: 0.09, fill: 'var(--fig-scalp)' },
  { r: 0.0873, fill: 'var(--fig-skull)' },
  { r: 0.0828, fill: 'var(--fig-csf)' },
  { r: 0.081, fill: 'var(--fig-brain-white)' },
];

export interface View {
  x0: number;
  x1: number;
  z0: number;
  z1: number;
}

export const ARC_VIEW: View = { x0: -0.098, x1: 0.098, z0: 0.0, z1: 0.098 };

/** Signed value → colour and opacity (orange positive, blue negative). */
export function signedStyle(v: number, vmax: number): { color: string; opacity: number } {
  return { color: v >= 0 ? 'var(--fig-pos)' : 'var(--fig-neg)', opacity: Math.min(1, Math.abs(v) / (vmax || 1)) };
}

export function ToyHead(props: {
  width?: number;
  view?: View;
  /** Source values along the arc (same order as SOURCE_DEG), drawn as coloured arc segments. */
  arc?: ArrayLike<number>;
  arcMax?: number;
  /** Number of electrodes to draw on the scalp. */
  nElec?: number;
  /** Electrode values (drawn as filled circles coloured by sign). */
  elecValues?: ArrayLike<number>;
  title?: string;
  children?: (sx: (x: number) => number, sz: (z: number) => number, scale: number) => ReactNode;
  ariaLabel?: string;
}) {
  const view = props.view ?? ARC_VIEW;
  const W = props.width ?? 360;
  const scale = W / (view.x1 - view.x0);
  const top = props.title ? 20 : 0;
  const H = Math.round((view.z1 - view.z0) * scale) + top;
  const sx = (x: number) => (x - view.x0) * scale;
  const sz = (z: number) => top + (view.z1 - z) * scale;
  const clip = `th-${W}-${H}-${Math.round(view.z0 * 1000)}`;
  const arcMax = props.arcMax ?? Math.max(1e-12, ...Array.from(props.arc ?? [0], (v) => Math.abs(v)));
  const half = (1.25 * Math.PI) / 180;
  const elecDeg = props.nElec ? electrodeDeg(props.nElec) : [];
  const elecMax = props.elecValues ? Math.max(1e-12, ...Array.from(props.elecValues, (v) => Math.abs(v))) : 1;
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={props.ariaLabel ?? props.title ?? 'Cross-section of the toy head'}>
      {props.title && (
        <text x={6} y={14} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>
          {props.title}
        </text>
      )}
      <defs>
        <clipPath id={clip}>
          <rect x={0} y={top} width={W} height={H - top} />
        </clipPath>
      </defs>
      <g clipPath={`url(#${clip})`}>
        {SHELLS.map((s) => (
          <circle key={s.r} cx={sx(0)} cy={sz(0)} r={s.r * scale} fill={s.fill} stroke="var(--border)" strokeWidth={0.6} />
        ))}
        {props.arc && (
          <>
            <circle cx={sx(0)} cy={sz(0)} r={CORTEX_RADIUS * scale} fill="none" stroke="var(--fig-muted)" strokeWidth={0.6} strokeDasharray="2 3" />
            {SOURCE_DEG.map((d, i) => {
              const v = props.arc![i];
              const { color, opacity } = signedStyle(v, arcMax);
              const th0 = (d * Math.PI) / 180 - half;
              const th1 = (d * Math.PI) / 180 + half;
              const r = CORTEX_RADIUS * scale;
              const p0 = [sx(0) + r * Math.sin(th0), sz(0) - r * Math.cos(th0)];
              const p1 = [sx(0) + r * Math.sin(th1), sz(0) - r * Math.cos(th1)];
              return <path key={i} d={`M${p0[0]},${p0[1]} A${r},${r} 0 0 1 ${p1[0]},${p1[1]}`} stroke={color} strokeOpacity={opacity} strokeWidth={7} fill="none" />;
            })}
          </>
        )}
        {props.children?.(sx, sz, scale)}
        {elecDeg.map((d, i) => {
          const t = (d * Math.PI) / 180;
          const x = SCALP_RADIUS * Math.sin(t);
          const z = SCALP_RADIUS * Math.cos(t);
          const v = props.elecValues?.[i];
          const st = v === undefined ? null : signedStyle(v, elecMax);
          return (
            <circle
              key={`e${i}`}
              cx={sx(x)}
              cy={sz(z)}
              r={3.4}
              fill={st ? st.color : 'var(--fig-ink)'}
              fillOpacity={st ? 0.25 + 0.75 * st.opacity : 0.85}
              stroke="var(--fig-ink)"
              strokeWidth={0.6}
            />
          );
        })}
      </g>
    </svg>
  );
}

/** Position of each source along the cortex, in cm from the vertex (negative = left). */
export const SOURCE_CM = SOURCE_DEG.map((d) => ((d * Math.PI) / 180) * CORTEX_RADIUS * 100);

/** Position of each electrode along the scalp, in cm from the vertex. */
export const electrodeCm = (m: number) => electrodeDeg(m).map((d) => ((d * Math.PI) / 180) * SCALP_RADIUS * 100);

export type Preset = 'one' | 'two' | 'patch';

export const PRESET_OPTIONS: { value: Preset; label: string }[] = [
  { value: 'one', label: 'One source' },
  { value: 'two', label: 'Two sources' },
  { value: 'patch', label: 'Extended patch' },
];

/** True source patterns (nA·m per source). One: 10 nA·m 3.7 cm right of the vertex (along the cortex); two: 10 and 7 nA·m 3.7 cm left and 1.8 cm right; patch: a 1 cm (s.d.) Gaussian patch 1.2 cm right, 3 nA·m at its centre. */
export function presetSources(p: Preset): Float64Array {
  const N = SOURCE_DEG.length;
  const j = new Float64Array(N);
  if (p === 'one') j[42] = 10;
  else if (p === 'two') {
    j[18] = 10;
    j[36] = 7;
  } else {
    const c = 10;
    SOURCE_DEG.forEach((d, i) => {
      const dist = (((d - c) * Math.PI) / 180) * CORTEX_RADIUS;
      j[i] = 3 * Math.exp(-0.5 * (dist / 0.01) ** 2);
    });
  }
  return j;
}
