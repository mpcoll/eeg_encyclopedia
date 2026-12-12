/** Top and side views of the digitization head (2D SVG), shared by the Electrode digitization demos. */
import { projectTop, type V3 } from '../../../lib/dsp/digitization';
import type { LoadedHead } from '../../../lib/data/digHead';

export interface Mark {
  /** Where the point is (head frame, mm). */
  p: V3;
  /** Optional arrow end (head frame, mm), already scaled. */
  q?: V3;
  color?: string;
  r?: number;
  label?: string;
  hollow?: boolean;
  cross?: boolean;
}

const S = 150; // px per unit

function MarkEl({ x, y, m, ax, ay, right }: { x: number; y: number; m: Mark; ax?: number; ay?: number; right: number }) {
  const c = m.color ?? 'var(--text-muted)';
  const r = m.r ?? 3;
  // Labels go to the right of the point, or to its left near the right edge of the view (about 6 units per character).
  const flip = m.label !== undefined && x + r + 2 + m.label.length * 6.5 > right;
  return (
    <g>
      {ax !== undefined && ay !== undefined && Math.hypot(ax - x, ay - y) > 0.5 && <Arrow x={x} y={y} ax={ax} ay={ay} c={c} />}
      {m.cross ? (
        <path d={`M${x - r} ${y - r}L${x + r} ${y + r}M${x - r} ${y + r}L${x + r} ${y - r}`} stroke={c} strokeWidth={2} />
      ) : (
        <circle cx={x} cy={y} r={r} fill={m.hollow ? 'none' : c} stroke={c} strokeWidth={m.hollow ? 1.3 : 0} />
      )}
      {m.label && (
        <text x={flip ? x - r - 2 : x + r + 2} y={y - r - 1} fontSize={10} fill="var(--text)" textAnchor={flip ? 'end' : 'start'}>
          {m.label}
        </text>
      )}
    </g>
  );
}

/** A line with a filled head in its own colour (SVG markers do not inherit the line's colour). */
function Arrow({ x, y, ax, ay, c }: { x: number; y: number; ax: number; ay: number; c: string }) {
  const L = Math.hypot(ax - x, ay - y);
  const ux = (ax - x) / L;
  const uy = (ay - y) / L;
  const h = Math.min(5, 0.6 * L);
  const bx = ax - ux * h;
  const by = ay - uy * h;
  const w = h * 0.55;
  return (
    <g>
      <line x1={x} y1={y} x2={bx} y2={by} stroke={c} strokeWidth={1.4} />
      <path d={`M${ax} ${ay}L${bx - uy * w} ${by + ux * w}L${bx + uy * w} ${by - ux * w}Z`} fill={c} />
    </g>
  );
}

/** Top view (azimuthal equidistant about the vertex of the fitted sphere; nose up). */
export function TopView({ head, marks, ariaLabel }: { head: LoadedHead; marks: Mark[]; ariaLabel: string }) {
  const xy = (p: V3) => {
    const [u, v] = projectTop(p, head.centre);
    return [u * S, -v * S] as const;
  };
  return (
    <svg viewBox={`${-S - 10} ${-S - 18} ${2 * S + 20} ${2 * S + 28}`} className="demo-plot" role="img" aria-label={ariaLabel} style={{ width: '100%', maxWidth: 360 }}>
      <circle cx={0} cy={0} r={0.75 * S} fill="none" stroke="var(--text-muted)" strokeWidth={1.2} />
      <path d={`M${-0.09 * S} ${-0.745 * S}L0 ${-0.86 * S}L${0.09 * S} ${-0.745 * S}`} fill="none" stroke="var(--text-muted)" strokeWidth={1.2} />
      <text x={0.12 * S} y={-0.86 * S} fontSize={10} fill="var(--text-muted)">
        nose
      </text>
      <text x={-S + 4} y={-0.2 * S} fontSize={10} fill="var(--text-muted)">
        L
      </text>
      <text x={S - 10} y={-0.2 * S} fontSize={10} fill="var(--text-muted)">
        R
      </text>
      {marks.map((m, i) => {
        const [x, y] = xy(m.p);
        const a = m.q ? xy(m.q) : undefined;
        return <MarkEl key={i} x={x} y={y} m={m} ax={a?.[0]} ay={a?.[1]} right={S + 10} />;
      })}
    </svg>
  );
}

/** Scalp outline seen from the left (y to the left, z up), from the scalp points. */
function silhouette(head: LoadedHead): string {
  const c = head.centre;
  const nb = 90;
  const rmax = new Array(nb).fill(0);
  for (const p of head.scalp) {
    const dy = p[1] - c[1];
    const dz = p[2] - c[2];
    const a = Math.atan2(dz, dy);
    const b = Math.floor(((a + Math.PI) / (2 * Math.PI)) * nb) % nb;
    rmax[b] = Math.max(rmax[b], Math.hypot(dy, dz));
  }
  const pts: string[] = [];
  for (let b = 0; b < nb; b++) {
    if (rmax[b] === 0) continue;
    const a = ((b + 0.5) / nb) * 2 * Math.PI - Math.PI;
    pts.push(`${(-Math.cos(a) * rmax[b]).toFixed(1)},${(-Math.sin(a) * rmax[b]).toFixed(1)}`);
  }
  return pts.join(' ');
}

const silCache = new WeakMap<LoadedHead, string>();

/** Orthographic view from the left (nose to the left), mm, centred on the fitted sphere. */
export function SideView({ head, marks, ariaLabel }: { head: LoadedHead; marks: Mark[]; ariaLabel: string }) {
  if (!silCache.has(head)) silCache.set(head, silhouette(head));
  const c = head.centre;
  const xy = (p: V3) => [-(p[1] - c[1]), -(p[2] - c[2])] as const;
  const R = 150;
  return (
    <svg viewBox={`${-R} ${-R} ${2 * R} ${2 * R - 40}`} className="demo-plot" role="img" aria-label={ariaLabel} style={{ width: '100%', maxWidth: 360 }}>
      <polyline points={silCache.get(head)} fill="none" stroke="var(--text-muted)" strokeWidth={1.2} />
      <text x={-R + 6} y={-R + 14} fontSize={10} fill="var(--text-muted)">
        front
      </text>
      {marks.map((m, i) => {
        const [x, y] = xy(m.p);
        const a = m.q ? xy(m.q) : undefined;
        return <MarkEl key={i} x={x} y={y} m={{ ...m, r: (m.r ?? 3) * 0.9 }} ax={a?.[0]} ay={a?.[1]} right={R} />;
      })}
    </svg>
  );
}
