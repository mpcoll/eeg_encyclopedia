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

type Box = [number, number, number, number];
const FS = 9;
const area = (a: Box, b: Box) =>
  Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));

/**
 * Where each electrode's name goes: above its dot when there is room, otherwise below, to the right
 * or to the left, whichever covers the fewest other dots, names and the head outline (greedy, the
 * emphasised electrodes first).
 */
function placeLabels(
  pts: { x: number; y: number; r: number; name: string; bold: boolean; show: boolean }[],
  head: { cx: number; cy: number; r: number },
  W: number,
  H: number,
) {
  // Other dots count with a margin, so a name is not squeezed in between two of them.
  const dotBoxes: Box[] = pts.map((p) => [p.x - p.r - 3, p.y - p.r - 3, p.x + p.r + 3, p.y + p.r + 3]);
  const placed: Box[] = [];
  const out = new Map<string, { x: number; y: number; anchor: 'start' | 'middle' | 'end' }>();
  const crossesHead = (b: Box) => {
    const dx = Math.max(b[0] - head.cx, 0, head.cx - b[2]);
    const dy = Math.max(b[1] - head.cy, 0, head.cy - b[3]);
    const near = Math.hypot(dx, dy);
    const far = Math.max(...[b[0], b[2]].flatMap((x) => [b[1], b[3]].map((y) => Math.hypot(x - head.cx, y - head.cy))));
    return near < head.r && far > head.r;
  };
  const order = pts.map((_, i) => i).filter((i) => pts[i].show).sort((a, b) => Number(pts[b].bold) - Number(pts[a].bold));
  for (const i of order) {
    const p = pts[i];
    const w = p.name.length * FS * (p.bold ? 0.64 : 0.6);
    const cands = [
      { x: p.x, y: p.y - p.r - 3, anchor: 'middle' as const, box: [p.x - w / 2, p.y - p.r - 3 - 7, p.x + w / 2, p.y - p.r - 3 + 1] as Box, bias: 0 },
      { x: p.x, y: p.y + p.r + 9, anchor: 'middle' as const, box: [p.x - w / 2, p.y + p.r + 2, p.x + w / 2, p.y + p.r + 10] as Box, bias: 5 },
      { x: p.x + p.r + 2, y: p.y + 3, anchor: 'start' as const, box: [p.x + p.r + 2, p.y - 4, p.x + p.r + 2 + w, p.y + 4] as Box, bias: p.bold ? 7 : 4 },
      { x: p.x - p.r - 2, y: p.y + 3, anchor: 'end' as const, box: [p.x - p.r - 2 - w, p.y - 4, p.x - p.r - 2, p.y + 4] as Box, bias: p.bold ? 7 : 4 },
    ];
    let best = cands[0];
    let bestCost = Infinity;
    for (const c of cands) {
      const b = c.box;
      let cost = c.bias;
      if (b[0] < 0 || b[2] > W || b[1] < 0 || b[3] > H) cost += 1000;
      dotBoxes.forEach((d, j) => j !== i && (cost += 3 * area(b, d)));
      placed.forEach((d) => (cost += 3 * area(b, [d[0] - 2, d[1] - 1, d[2] + 2, d[3] + 1])));
      if (crossesHead(b)) cost += 20;
      if (cost < bestCost) [best, bestCost] = [c, cost];
    }
    placed.push(best.box);
    out.set(p.name, { x: best.x, y: best.y, anchor: best.anchor });
  }
  return out;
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
  const pts = dots.map((d) => {
    const [x, y] = xy(d.u);
    const r = d.emphasis ? 7 : 5.5;
    return { x, y, r: d.ring ? r + 4 : r, name: d.name, bold: !!d.emphasis, show: d.label !== false };
  });
  const labels = placeLabels(pts, { cx, cy, r: head }, W, H);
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
            {labels.has(d.name) && (
              <text
                x={labels.get(d.name)!.x}
                y={labels.get(d.name)!.y}
                className="tick"
                textAnchor={labels.get(d.name)!.anchor}
                style={{ fontWeight: d.emphasis ? 700 : 400, fontSize: FS, fill: d.emphasis ? 'var(--text)' : undefined }}
              >
                {d.name}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}
