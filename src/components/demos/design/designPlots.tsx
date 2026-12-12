/** Small SVG plots for the Design & recording demos: step traces and histograms. */
import { linearScale, niceTicks } from '../ui';

export interface StepTrace {
  /** Change points (x) and the value after each; drawn as a step function up to xMax. */
  x: number[];
  y: number[];
  color: string;
  width?: number;
  dashed?: boolean;
}

export function StepPlot(props: {
  traces: StepTrace[];
  xDomain: [number, number];
  yDomain: [number, number];
  height?: number;
  width?: number;
  xLabel?: string;
  yLabel?: string;
  /** Sample dots. */
  dots?: { x: number; y: number; color?: string }[];
  vlines?: { x: number; label?: string; color?: string }[];
  yTicks?: number[];
  ariaLabel?: string;
}) {
  const W = props.width ?? 640;
  const H = props.height ?? 220;
  const m = { top: 14, right: 14, bottom: props.xLabel ? 42 : 26, left: props.yLabel ? 56 : 40 };
  const sx = linearScale(props.xDomain, [m.left, W - m.right]);
  const sy = linearScale(props.yDomain, [H - m.bottom, m.top]);
  const xt = niceTicks(props.xDomain[0], props.xDomain[1], 8);
  const yt = props.yTicks ?? niceTicks(props.yDomain[0], props.yDomain[1], 4);
  const path = (tr: StepTrace) => {
    let d = '';
    for (let i = 0; i < tr.x.length; i++) {
      const x0 = sx(Math.max(tr.x[i], props.xDomain[0]));
      const x1 = sx(i + 1 < tr.x.length ? Math.min(tr.x[i + 1], props.xDomain[1]) : props.xDomain[1]);
      const y = sy(tr.y[i]);
      d += `${i === 0 ? 'M' : 'L'}${x0.toFixed(1)},${y.toFixed(1)}L${x1.toFixed(1)},${y.toFixed(1)}`;
    }
    return d;
  };
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={props.ariaLabel ?? 'step plot'}>
      {yt.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
            {v}
          </text>
        </g>
      ))}
      {xt.map((v) => (
        <text key={`x${v}`} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">
          {v}
        </text>
      ))}
      <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
      {props.vlines?.map((v, i) => (
        <g key={`v${i}`}>
          <line x1={sx(v.x)} x2={sx(v.x)} y1={m.top} y2={H - m.bottom} stroke={v.color ?? 'var(--text-muted)'} strokeDasharray="3 3" />
          {v.label && (
            // to the left of the line when it is near the right edge (about 7 units per character at 11 px)
            <text
              x={sx(v.x) + (sx(v.x) + 4 + v.label.length * 7.5 > W - 2 ? -4 : 4)}
              y={m.top + 10}
              textAnchor={sx(v.x) + 4 + v.label.length * 7.5 > W - 2 ? 'end' : 'start'}
              className="tick"
            >
              {v.label}
            </text>
          )}
        </g>
      ))}
      {props.traces.map((tr, i) => (
        <path key={i} d={path(tr)} fill="none" stroke={tr.color} strokeWidth={tr.width ?? 1.6} strokeDasharray={tr.dashed ? '5 4' : undefined} />
      ))}
      {props.dots?.map((d, i) => (
        <circle key={`d${i}`} cx={sx(d.x)} cy={sy(d.y)} r={2.6} fill={d.color ?? 'var(--accent)'} />
      ))}
      {props.xLabel && (
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
          {props.xLabel}
        </text>
      )}
      {props.yLabel && (
        <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          {props.yLabel}
        </text>
      )}
    </svg>
  );
}

/** Histogram of values with fixed bin width. */
export function Histogram(props: {
  values: ArrayLike<number>;
  binWidth: number;
  xDomain: [number, number];
  color?: string;
  height?: number;
  width?: number;
  xLabel?: string;
  vlines?: { x: number; label?: string; color?: string }[];
  ariaLabel?: string;
}) {
  const W = props.width ?? 400;
  const H = props.height ?? 200;
  const m = { top: 14, right: 14, bottom: props.xLabel ? 42 : 26, left: 46 };
  const [x0, x1] = props.xDomain;
  const nb = Math.max(1, Math.round((x1 - x0) / props.binWidth));
  const counts = new Array(nb).fill(0);
  for (let i = 0; i < props.values.length; i++) {
    const v = props.values[i];
    const b = Math.floor((v - x0) / props.binWidth);
    counts[Math.min(nb - 1, Math.max(0, b))]++;
  }
  const frac = counts.map((c) => c / props.values.length);
  const yMax = Math.max(0.05, ...frac);
  const sx = linearScale([x0, x1], [m.left, W - m.right]);
  const sy = linearScale([0, yMax], [H - m.bottom, m.top]);
  const xt = niceTicks(x0, x1, 6);
  const yt = niceTicks(0, yMax, 3);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={props.ariaLabel ?? 'histogram'}>
      {yt.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
            {Math.round(v * 100)}%
          </text>
        </g>
      ))}
      {frac.map((f, i) =>
        f > 0 ? (
          <rect
            key={i}
            x={sx(x0 + i * props.binWidth) + 0.5}
            y={sy(f)}
            width={Math.max(1, sx(x0 + (i + 1) * props.binWidth) - sx(x0 + i * props.binWidth) - 1)}
            height={sy(0) - sy(f)}
            fill={props.color ?? 'var(--accent)'}
            opacity={0.8}
          />
        ) : null,
      )}
      {xt.map((v) => (
        <text key={`x${v}`} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">
          {v}
        </text>
      ))}
      <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
      {props.vlines?.map((v, i) => (
        <g key={`v${i}`}>
          <line x1={sx(v.x)} x2={sx(v.x)} y1={m.top} y2={H - m.bottom} stroke={v.color ?? 'var(--text-muted)'} strokeDasharray="3 3" />
          {v.label && (
            // to the left of the line when it is near the right edge (about 7 units per character at 11 px)
            <text
              x={sx(v.x) + (sx(v.x) + 4 + v.label.length * 7.5 > W - 2 ? -4 : 4)}
              y={m.top + 10}
              textAnchor={sx(v.x) + 4 + v.label.length * 7.5 > W - 2 ? 'end' : 'start'}
              className="tick"
            >
              {v.label}
            </text>
          )}
        </g>
      ))}
      {props.xLabel && (
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
          {props.xLabel}
        </text>
      )}
    </svg>
  );
}

/** Segmented control that wraps onto several lines on narrow screens (same look as ui Segmented). */
export function WrapSeg<T extends string>(props: { label?: string; options: { value: T; label: string }[]; value: T; onChange: (v: T) => void }) {
  return (
    <div style={{ maxWidth: '100%' }}>
      {props.label && <div className="demo-sub">{props.label}</div>}
      <div className="demo-seg" role="group" aria-label={props.label} style={{ flexWrap: 'wrap', maxWidth: '100%' }}>
        {props.options.map((o) => (
          <button key={o.value} type="button" aria-pressed={o.value === props.value} onClick={() => props.onChange(o.value)}>
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}
