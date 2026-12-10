/**
 * One bar per channel for a bad-channel metric, with the threshold as a dashed line; bars of
 * flagged channels are drawn in the pitfall colour (preprocessing/bad-channels).
 */
import { linearScale, niceTicks } from '../ui';

export default function MetricBars(props: {
  names: string[];
  values: number[];
  flagged: boolean[];
  /** Threshold(s) drawn as dashed lines. */
  thresholds: number[];
  yDomain: [number, number];
  title: string;
  yLabel?: string;
  width?: number;
  height?: number;
  selected?: string;
  /** Colour of flagged bars (default: the pitfall colour). */
  flagColor?: string;
}) {
  const { names, values, flagged, thresholds, yDomain, title, yLabel, selected, flagColor = 'var(--c-pitfall)' } = props;
  const W = props.width ?? 640;
  const H = props.height ?? 150;
  const m = { top: 22, right: 10, bottom: 34, left: 46 };
  const sy = linearScale(yDomain, [H - m.bottom, m.top]);
  const bw = (W - m.left - m.right) / names.length;
  const clamp = (v: number) => Math.max(yDomain[0], Math.min(yDomain[1], v));
  const y0 = sy(clamp(0));
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title}>
      <text x={m.left} y={14} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{title}</text>
      {niceTicks(yDomain[0], yDomain[1], 4).map((t) => (
        <g key={t}>
          <line x1={m.left} x2={W - m.right} y1={sy(t)} y2={sy(t)} stroke="var(--border)" strokeWidth={0.6} />
          <text x={m.left - 5} y={sy(t) + 3} className="tick" textAnchor="end">{t}</text>
        </g>
      ))}
      {yLabel && (
        <text className="label" transform={`translate(12 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
      )}
      {values.map((v, i) => {
        const x = m.left + i * bw;
        const yv = Number.isFinite(v) ? sy(clamp(v)) : sy(yDomain[1]);
        const over = Number.isFinite(v) && (v > yDomain[1] || v < yDomain[0]);
        return (
          <g key={names[i]}>
            <title>{`${names[i]}: ${Number.isFinite(v) ? v.toFixed(2) : 'n/a'}`}</title>
            <rect
              x={x + bw * 0.15}
              width={bw * 0.7}
              y={Math.min(yv, y0)}
              height={Math.max(1, Math.abs(y0 - yv))}
              fill={flagged[i] ? flagColor : 'var(--accent)'}
              opacity={flagged[i] ? 1 : 0.5}
            />
            {over && <text x={x + bw / 2} y={yv - 2} className="tick" textAnchor="middle" style={{ fontSize: 8 }}>▲</text>}
            <text
              x={x + bw / 2}
              y={H - m.bottom + 10}
              className="tick"
              textAnchor="end"
              transform={`rotate(-60 ${x + bw / 2} ${H - m.bottom + 10})`}
              style={{ fontSize: 8.5, fontWeight: names[i] === selected || flagged[i] ? 700 : 400 }}
            >
              {names[i]}
            </text>
          </g>
        );
      })}
      {thresholds.map((t) => (
        <line key={t} x1={m.left} x2={W - m.right} y1={sy(clamp(t))} y2={sy(clamp(t))} stroke="var(--c-pitfall)" strokeDasharray="5 3" strokeWidth={1.2} />
      ))}
    </svg>
  );
}
