/** Shared drawing helpers for the graph-metrics and connectivity demos: a network drawn on a head. */
import type { ReactElement } from 'react';
import type { Adjacency } from '../../../lib/dsp/graph';

export const COMMUNITY_COLORS = [
  'var(--fig-neg)',
  'var(--fig-pos)',
  'var(--fig-accent)',
  'var(--fig-neuron)',
  'var(--c-decide)',
  'var(--fig-muted)',
  'var(--c-math)',
  'var(--c-choose)',
];

export interface HeadLayout {
  /** Positions in SVG units (0..size). */
  xy: [number, number][];
  cx: number;
  cy: number;
  r: number;
  size: number;
}

/**
 * Map MNE topomap positions to an SVG square. The head circle passes through Fpz, Oz, T7 and T8
 * (the 10-20 circumference), as in MNE's topomap plots.
 */
export function headLayout(channels: string[], pos2d: [number, number][], size = 300): HeadLayout {
  const idx = (n: string) => channels.findIndex((c) => c.toLowerCase() === n.toLowerCase());
  const ref = ['Fpz', 'Oz', 'T7', 'T8'].map(idx).filter((i) => i >= 0);
  let cx0 = 0;
  let cy0 = 0;
  for (const i of ref) {
    cx0 += pos2d[i][0] / ref.length;
    cy0 += pos2d[i][1] / ref.length;
  }
  let r0 = 0;
  for (const i of ref) r0 += Math.hypot(pos2d[i][0] - cx0, pos2d[i][1] - cy0) / ref.length;
  let ext = r0;
  for (const p of pos2d) ext = Math.max(ext, Math.hypot(p[0] - cx0, p[1] - cy0));
  const scale = (size * 0.44) / Math.max(ext, r0 * 1.12);
  const c = size / 2;
  return {
    xy: pos2d.map((p) => [c + (p[0] - cx0) * scale, c - (p[1] - cy0) * scale]),
    cx: c,
    cy: c,
    r: r0 * scale,
    size,
  };
}

export function HeadGraph(props: {
  layout: HeadLayout;
  /** Edges drawn: binary adjacency (n × n). */
  A: Adjacency;
  /** Optional weights (n × n) for edge opacity. */
  W?: ArrayLike<number>;
  weightRange?: [number, number];
  nodeColors?: string[];
  /** Node radius per node (SVG units). */
  nodeSize?: number[];
  edgeColor?: string;
  title?: string;
  ariaLabel: string;
  labels?: string[];
}) {
  const { layout, A, W } = props;
  const n = layout.xy.length;
  const { cx, cy, r, size } = layout;
  const lines: ReactElement[] = [];
  const [w0, w1] = props.weightRange ?? [0, 1];
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      if (!A[i * n + j]) continue;
      const op = W ? 0.25 + 0.6 * Math.max(0, Math.min(1, (W[i * n + j] - w0) / (w1 - w0 || 1))) : 0.55;
      lines.push(
        <line
          key={`${i}-${j}`}
          x1={layout.xy[i][0]}
          y1={layout.xy[i][1]}
          x2={layout.xy[j][0]}
          y2={layout.xy[j][1]}
          stroke={props.edgeColor ?? 'var(--fig-ink)'}
          strokeOpacity={op}
          strokeWidth={0.9}
        />,
      );
    }
  const top = props.title ? 20 : 0;
  return (
    <svg className="demo-plot" viewBox={`0 0 ${size} ${size + top}`} role="img" aria-label={props.ariaLabel}>
      {props.title && (
        <text x={size / 2} y={14} textAnchor="middle" className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>
          {props.title}
        </text>
      )}
      <g transform={`translate(0 ${top})`}>
        <circle cx={cx} cy={cy} r={r} fill="none" stroke="var(--text-muted)" strokeWidth={1.3} />
        <path d={`M${cx - 10},${cy - r + 1} L${cx},${cy - r - 13} L${cx + 10},${cy - r + 1}`} fill="none" stroke="var(--text-muted)" strokeWidth={1.3} />
        <path d={`M${cx - r},${cy - 12} q-9,4 -9,12 q0,8 9,12`} fill="none" stroke="var(--text-muted)" strokeWidth={1.3} />
        <path d={`M${cx + r},${cy - 12} q9,4 9,12 q0,8 -9,12`} fill="none" stroke="var(--text-muted)" strokeWidth={1.3} />
        {lines}
        {layout.xy.map(([x, y], i) => (
          <circle
            key={i}
            cx={x}
            cy={y}
            r={props.nodeSize ? props.nodeSize[i] : 3.2}
            fill={props.nodeColors ? props.nodeColors[i] : 'var(--bg-elev)'}
            stroke="var(--fig-ink)"
            strokeWidth={0.7}
          >
            {props.labels && <title>{props.labels[i]}</title>}
          </circle>
        ))}
      </g>
    </svg>
  );
}

/** Node radius from degree: grows with the square root of degree. */
export function degreeSizes(deg: ArrayLike<number>, base = 2.2, k = 0.75): number[] {
  return Array.from(deg, (d) => base + k * Math.sqrt(d));
}

/** Mean and standard error of a list. */
export function meanSe(v: number[]): { mean: number; se: number } {
  const n = v.length;
  const m = v.reduce((s, x) => s + x, 0) / n;
  const sd = Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / Math.max(1, n - 1));
  return { mean: m, se: sd / Math.sqrt(n) };
}
