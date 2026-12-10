/** Strip plot of per-participant scores in a few groups, with group means (Measuring ERPs demos). */
import { linearScale, niceTicks } from '../ui';

export default function EMStrip(props: {
  groups: { label: string; values: number[]; color: string }[];
  yLabel: string;
  /** Optional horizontal reference line (e.g. the true value, or 0). */
  refLine?: { y: number; label?: string };
  height?: number;
}) {
  const W = 400;
  const H = props.height ?? 240;
  const m = { top: 12, right: 14, bottom: 42, left: 56 };
  const all = props.groups
    .flatMap((g) => g.values)
    .concat(props.refLine ? [props.refLine.y] : [])
    .filter(Number.isFinite);
  const lo = all.length ? Math.min(...all) : 0;
  const hi = all.length ? Math.max(...all) : 1;
  const pad = (hi - lo) * 0.08 || 1;
  const sy = linearScale([lo - pad, hi + pad], [H - m.bottom, m.top]);
  const gw = (W - m.left - m.right) / props.groups.length;
  const yt = niceTicks(lo - pad, hi + pad, 5);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${props.yLabel} per participant`}>
      {yt.map((v) => (
        <g key={v}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">{v}</text>
        </g>
      ))}
      {props.refLine && (
        <>
          <line x1={m.left} x2={W - m.right} y1={sy(props.refLine.y)} y2={sy(props.refLine.y)} stroke="var(--text-muted)" strokeDasharray="5 4" />
          {props.refLine.label && (
            <text x={W - m.right - 2} y={sy(props.refLine.y) - 4} className="tick" textAnchor="end">{props.refLine.label}</text>
          )}
        </>
      )}
      {props.groups.map((g, gi) => {
        const cx = m.left + gw * (gi + 0.5);
        const vals = g.values.filter(Number.isFinite);
        const mean = vals.reduce((s, v) => s + v, 0) / vals.length;
        return (
          <g key={g.label}>
            {g.values.map((v, i) =>
              Number.isFinite(v) ? <circle key={i} cx={cx + ((((i * 37) % 17) / 16) - 0.5) * gw * 0.45} cy={sy(v)} r={3.5} fill={g.color} opacity={0.75} /> : null,
            )}
            {Number.isFinite(mean) && <line x1={cx - gw * 0.3} x2={cx + gw * 0.3} y1={sy(mean)} y2={sy(mean)} stroke={g.color} strokeWidth={2.5} />}
            <text x={cx} y={H - m.bottom + 16} className="tick" textAnchor="middle">{g.label}</text>
          </g>
        );
      })}
      <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">{props.yLabel}</text>
    </svg>
  );
}
