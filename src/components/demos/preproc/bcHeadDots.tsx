/**
 * Electrode positions on a schematic head seen from above (same projection as HeadMap), each drawn
 * as a coloured dot, with optional lines between electrodes. Used by the bad-channel demos.
 */
import { project } from '../foundations/HeadMap';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';

export interface Dot {
  name: string;
  u: Vec3;
  fill: string;
  /** Larger dot, bold label. */
  emphasis?: boolean;
  /** Ring drawn around the dot. */
  ring?: string;
  label?: boolean;
}

export default function HeadDots(props: {
  dots: Dot[];
  lines?: { a: Vec3; b: Vec3; color: string; width?: number }[];
  title?: string;
  onSelect?: (name: string) => void;
  width?: number;
}) {
  const { dots, lines = [], title, onSelect } = props;
  const W = props.width ?? 300;
  const top = title ? 22 : 6;
  const R = 118;
  const cx = W / 2;
  const cy = top + 14 + R * 0.78;
  const H = cy + R * 0.95;
  const head = R * (90 / 120);
  const xy = (u: Vec3) => {
    const [px, py] = project(u);
    return [cx + px * R, cy - py * R];
  };
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? 'Electrode map'} style={{ maxWidth: W }}>
      {title && <text x={6} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{title}</text>}
      <circle cx={cx} cy={cy} r={head} fill="none" stroke="var(--text-muted)" strokeWidth={1.3} />
      <path d={`M${cx - 9},${cy - head + 1} L${cx},${cy - head - 12} L${cx + 9},${cy - head + 1}`} fill="none" stroke="var(--text-muted)" strokeWidth={1.3} />
      <path d={`M${cx - head},${cy - 12} q-9,12 0,24`} fill="none" stroke="var(--text-muted)" strokeWidth={1.3} />
      <path d={`M${cx + head},${cy - 12} q9,12 0,24`} fill="none" stroke="var(--text-muted)" strokeWidth={1.3} />
      {lines.map((l, i) => {
        const [x1, y1] = xy(l.a);
        const [x2, y2] = xy(l.b);
        return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke={l.color} strokeWidth={l.width ?? 3} strokeLinecap="round" />;
      })}
      {dots.map((d) => {
        const [x, y] = xy(d.u);
        const r = d.emphasis ? 7 : 5.5;
        return (
          <g
            key={d.name}
            onClick={onSelect ? () => onSelect(d.name) : undefined}
            style={{ cursor: onSelect ? 'pointer' : undefined }}
          >
            <title>{d.name}</title>
            {d.ring && <circle cx={x} cy={y} r={r + 3} fill="none" stroke={d.ring} strokeWidth={2} />}
            <circle cx={x} cy={y} r={r} fill={d.fill} stroke="var(--text)" strokeWidth={0.8} />
            {d.label !== false && (
              <text x={x} y={y - r - 3} className="tick" textAnchor="middle" style={{ fontWeight: d.emphasis ? 700 : 400, fontSize: 9 }}>
                {d.name}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}
