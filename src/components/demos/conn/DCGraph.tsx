import { useId, type ReactElement } from 'react';
import { px } from '../ui';

/** Small directed graph for the directed-connectivity demos: nodes on a triangle (or a line),
 *  one curved arrow per ordered pair, width growing with the value, faint below the chance level. */

export interface DCGraphProps {
  names: string[];
  /** values[target * n + source] */
  values: ArrayLike<number>;
  chance: number;
  title: string;
  /** Scale: the value drawn with the widest arrow. */
  max?: number;
  /** True connections [target, source], drawn as a thin grey guide. */
  truth?: [number, number][];
}

export default function DCGraph({ names, values, chance, title, max = 0.5, truth = [] }: DCGraphProps) {
  const uid = useId().replace(/[^a-zA-Z0-9]/g, '');
  const n = names.length;
  const W = 260;
  const H = n === 2 ? 130 : 220;
  const pos = n === 2 ? [[50, 70], [210, 70]] : [[50, 50], [210, 50], [130, 185]];
  const R = 20;
  const arrows: ReactElement[] = [];
  for (let s = 0; s < n; s++)
    for (let t = 0; t < n; t++) {
      if (s === t) continue;
      const v = values[t * n + s];
      const [x1, y1] = pos[s];
      const [x2, y2] = pos[t];
      const dx = x2 - x1;
      const dy = y2 - y1;
      const L = Math.hypot(dx, dy);
      const ux = dx / L;
      const uy = dy / L;
      // offset to the right of the direction of travel, so the two directions do not overlap
      const ox = -uy * 9;
      const oy = ux * 9;
      const sx = x1 + ux * (R + 2) + ox;
      const sy = y1 + uy * (R + 2) + oy;
      const ex = x2 - ux * (R + 6) + ox;
      const ey = y2 - uy * (R + 6) + oy;
      const sig = v > chance;
      const w = sig ? px(1.5 + 7 * Math.min(1, Math.sqrt(Math.max(0, v) / max))) : 1;
      const isTrue = truth.some(([tt, ss]) => tt === t && ss === s);
      const mx = (sx + ex) / 2 + ox * 1.6;
      const my = (sy + ey) / 2 + oy * 1.6;
      arrows.push(
        <g key={`${s}-${t}`}>
          {isTrue && <line x1={sx} y1={sy} x2={ex} y2={ey} stroke="var(--text-muted)" strokeWidth={w + 5} strokeOpacity={0.18} strokeLinecap="round" />}
          <line
            x1={sx}
            y1={sy}
            x2={ex}
            y2={ey}
            stroke={sig ? 'var(--accent)' : 'var(--text-muted)'}
            strokeWidth={w}
            strokeDasharray={sig ? undefined : '3 3'}
            markerEnd={sig ? `url(#dcg-ah${uid})` : `url(#dcg-ahm${uid})`}
          />
          <text x={mx} y={my + 4} className="tick" textAnchor="middle" style={{ fontWeight: sig ? 600 : 400 }}>
            {v < 0.0005 ? '0' : v < 0.01 ? v.toFixed(3) : v.toFixed(2)}
          </text>
        </g>,
      );
    }
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title} style={{ maxWidth: 300, display: 'block', margin: '0 auto' }}>
      <defs>
        <marker id={`dcg-ah${uid}`} viewBox="0 0 10 10" refX="5" refY="5" markerWidth="3" markerHeight="3" orient="auto">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="var(--accent)" />
        </marker>
        <marker id={`dcg-ahm${uid}`} viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="var(--text-muted)" />
        </marker>
      </defs>
      {arrows}
      {pos.map(([x, y], i) => (
        <g key={i}>
          <circle cx={x} cy={y} r={R} fill="var(--bg)" stroke="var(--text)" strokeWidth={1.5} />
          <text x={x} y={y + 5} textAnchor="middle" className="label" style={{ fontWeight: 600 }}>
            {names[i]}
          </text>
        </g>
      ))}
    </svg>
  );
}
