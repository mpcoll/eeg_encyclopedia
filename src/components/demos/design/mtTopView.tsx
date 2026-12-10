/**
 * Top view of electrode positions on the fitted sphere (azimuthal equidistant projection about the
 * vertex, front at the top, left on the left), with a head outline at 90° from the vertex.
 */
import type { ReactNode } from 'react';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';

export const TOP_MAX_DEG = 125;

/** Screen position in units of the disk radius (rho = 1 at TOP_MAX_DEG from the vertex). */
export function topProject(u: Vec3): [number, number] {
  const th = (Math.acos(Math.max(-1, Math.min(1, u[2]))) * 180) / Math.PI;
  const h = Math.hypot(u[0], u[1]);
  const rho = th / TOP_MAX_DEG;
  return h > 0 ? [(u[0] / h) * rho, (u[1] / h) * rho] : [0, 0];
}

const norm = (v: Vec3): Vec3 => {
  const n = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / n, v[1] / n, v[2] / n];
};

/** Point along the great circle from a (t = 0) to b (t = 1); t outside [0, 1] extrapolates. */
export function slerp(a: Vec3, b: Vec3, t: number): Vec3 {
  const c = Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
  const om = Math.acos(c);
  if (om < 1e-9) return a;
  const s = Math.sin(om);
  const ka = Math.sin((1 - t) * om) / s;
  const kb = Math.sin(t * om) / s;
  return norm([ka * a[0] + kb * b[0], ka * a[1] + kb * b[1], ka * a[2] + kb * b[2]]);
}

/** SVG path through a chain of points on the sphere, following great circles between them. */
export function arcPath(chain: Vec3[], toXY: (u: Vec3) => [number, number], steps = 12): string {
  let d = '';
  for (let i = 0; i + 1 < chain.length; i++)
    for (let k = i === 0 ? 0 : 1; k <= steps; k++) {
      const [x, y] = toXY(slerp(chain[i], chain[i + 1], k / steps));
      d += `${d ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`;
    }
  return d;
}

/** The frame: head outline (90° from the vertex), nose and ears, in an SVG of size W × W. */
export function TopFrame(props: { W: number; R: number; children?: ReactNode; ariaLabel: string; extraHeight?: number }) {
  const { W, R } = props;
  const c = W / 2;
  const r90 = (90 / TOP_MAX_DEG) * R;
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${W + (props.extraHeight ?? 0)}`} role="img" aria-label={props.ariaLabel}>
      <circle cx={c} cy={c} r={R} fill="none" stroke="var(--border)" strokeDasharray="2 4" />
      <circle cx={c} cy={c} r={r90} fill="none" stroke="var(--text-muted)" strokeWidth={1.4} />
      <path d={`M${c - 12},${c - r90 + 1} L${c},${c - r90 - 16} L${c + 12},${c - r90 + 1}`} fill="none" stroke="var(--text-muted)" strokeWidth={1.4} />
      <path d={`M${c - r90},${c - 14} q-10,4 -10,14 q0,10 10,14`} fill="none" stroke="var(--text-muted)" strokeWidth={1.4} />
      <path d={`M${c + r90},${c - 14} q10,4 10,14 q0,10 -10,14`} fill="none" stroke="var(--text-muted)" strokeWidth={1.4} />
      {props.children}
    </svg>
  );
}
