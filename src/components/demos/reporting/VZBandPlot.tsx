/** Waveforms with confidence bands, optional thin individual traces, and a polarity switch. */
import { linearScale, niceTicks } from '../ui';

export interface BandSeries {
  y: ArrayLike<number>;
  lo?: ArrayLike<number>;
  hi?: ArrayLike<number>;
  color: string;
  label?: string;
  width?: number;
  opacity?: number;
  dashed?: boolean;
}

function path(x: ArrayLike<number>, y: ArrayLike<number>, sx: (v: number) => number, sy: (v: number) => number) {
  let d = '';
  for (let i = 0; i < y.length; i++) d += `${i ? 'L' : 'M'}${sx(x[i]).toFixed(1)},${sy(y[i]).toFixed(1)}`;
  return d;
}

export default function VZBandPlot(props: {
  x: ArrayLike<number>;
  series: BandSeries[];
  yDomain: [number, number];
  negativeUp?: boolean;
  xLabel?: string;
  yLabel?: string;
  title?: string;
  /** x-intervals to shade (e.g. where an interval excludes zero). */
  spans?: [number, number][];
  spanLabel?: string;
  width?: number;
  height?: number;
  legend?: boolean;
}) {
  const { x, series, yDomain, negativeUp = false, xLabel, yLabel, title, spans, spanLabel, legend = true } = props;
  const W = props.width ?? 640;
  const H = props.height ?? 260;
  const m = { top: title ? 26 : 12, right: 14, bottom: xLabel ? 42 : 26, left: yLabel ? 58 : 40 };
  const sx = linearScale([x[0], x[x.length - 1]], [m.left, W - m.right]);
  const range: [number, number] = negativeUp ? [m.top, H - m.bottom] : [H - m.bottom, m.top];
  const syRaw = linearScale(yDomain, range);
  const sy = (v: number) => Math.max(m.top - 2, Math.min(H - m.bottom + 2, syRaw(v)));
  const yt = niceTicks(yDomain[0], yDomain[1], 5);
  const xt = niceTicks(x[0], x[x.length - 1], 6);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? 'waveforms'}>
      {title && <text x={m.left} y={16} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{title}</text>}
      {spans?.map(([a, b], i) => (
        <rect key={`s${i}`} x={sx(a)} y={m.top} width={Math.max(1, sx(b) - sx(a))} height={H - m.top - m.bottom} fill="var(--accent)" opacity={0.13} />
      ))}
      {spanLabel && spans && spans.length > 0 && <text x={W - m.right - 4} y={m.top + 12} className="tick" textAnchor="end">{spanLabel}</text>}
      {yt.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">{v}</text>
        </g>
      ))}
      {xt.map((v) => (
        <text key={`x${v}`} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">{v}</text>
      ))}
      <line x1={m.left} x2={W - m.right} y1={sy(0)} y2={sy(0)} stroke="var(--text-muted)" strokeWidth={1} />
      <line x1={sx(0)} x2={sx(0)} y1={m.top} y2={H - m.bottom} stroke="var(--text-muted)" strokeDasharray="3 3" />
      {series.map((s, i) =>
        s.lo && s.hi ? (
          <path
            key={`b${i}`}
            d={`${path(x, s.hi, sx, sy)} ${Array.from(s.lo, (v, j) => j)
              .reverse()
              .map((j) => `L${sx(x[j]).toFixed(1)},${sy(s.lo![j]).toFixed(1)}`)
              .join('')} Z`}
            fill={s.color}
            opacity={0.2}
            stroke="none"
          />
        ) : null,
      )}
      {series.map((s, i) => (
        <path key={`l${i}`} d={path(x, s.y, sx, sy)} fill="none" stroke={s.color} strokeWidth={s.width ?? 1.8} opacity={s.opacity ?? 1} strokeDasharray={s.dashed ? '5 4' : undefined} />
      ))}
      <text x={W - m.right - 4} y={H - m.bottom - 6} className="tick" textAnchor="end">{negativeUp ? 'negative plotted up' : 'positive plotted up'}</text>
      {legend &&
        series
          .filter((s) => s.label)
          .map((s, i) => (
            <g key={`g${i}`} transform={`translate(${m.left + 10}, ${m.top + 8 + i * 15})`}>
              <line x1={0} x2={16} y1={0} y2={0} stroke={s.color} strokeWidth={2.2} />
              <text x={21} y={4} className="tick">{s.label}</text>
            </g>
          ))}
      {xLabel && <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">{xLabel}</text>}
      {yLabel && <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">{yLabel}</text>}
    </svg>
  );
}
