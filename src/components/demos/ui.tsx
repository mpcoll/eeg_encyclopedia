/**
 * Shared UI primitives for interactive demos (sliders, simple SVG plots).
 * Keep demos visually consistent by building them from these pieces.
 */
import { useId } from 'react';

/* ---------- Slider ---------- */
export function Slider(props: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  unit?: string;
  format?: (v: number) => string;
  onChange: (v: number) => void;
}) {
  const id = useId();
  const { label, value, min, max, step = 1, unit, format, onChange } = props;
  return (
    <div className="demo-slider">
      <label htmlFor={id}>
        {label}
        <output htmlFor={id}>
          {format ? format(value) : value}
          {unit ? ` ${unit}` : ''}
        </output>
      </label>
      <input id={id} type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </div>
  );
}

/* ---------- Scales & ticks ---------- */
export function linearScale(domain: [number, number], range: [number, number]) {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const k = (r1 - r0) / (d1 - d0 || 1);
  return (v: number) => r0 + (v - d0) * k;
}

export function niceTicks(min: number, max: number, count = 5): number[] {
  const span = max - min;
  if (!isFinite(span) || span <= 0) return [min];
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm >= 5 ? 10 : norm >= 2 ? 5 : norm >= 1 ? 2 : 1) * mag;
  const ticks: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) ticks.push(Number(v.toFixed(10)));
  return ticks;
}

/* ---------- Line plot ---------- */
export const seriesColors = ['var(--accent)', 'var(--c-pitfall)', 'var(--c-decide)', 'var(--c-choose)', 'var(--c-math)'];

export function LinePlot(props: {
  x: number[];
  series: { y: number[]; label?: string; color?: string; dashed?: boolean }[];
  xLabel?: string;
  yLabel?: string;
  yDomain?: [number, number];
  xDomain?: [number, number];
  height?: number;
}) {
  const { x, series, xLabel, yLabel, height = 240 } = props;
  const W = 640;
  const H = height;
  const m = { top: 12, right: 14, bottom: xLabel ? 42 : 26, left: yLabel ? 56 : 40 };
  const xDomain = props.xDomain ?? [x[0], x[x.length - 1]];
  const allY = series.flatMap((s) => s.y);
  const yDomain = props.yDomain ?? [Math.min(...allY), Math.max(...allY)];
  const sx = linearScale(xDomain, [m.left, W - m.right]);
  const sy = linearScale(yDomain, [H - m.bottom, m.top]);
  const xt = niceTicks(xDomain[0], xDomain[1], 6);
  const yt = niceTicks(yDomain[0], yDomain[1], 4);

  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={yLabel && xLabel ? `${yLabel} vs ${xLabel}` : 'plot'}>
      {yt.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">{v}</text>
        </g>
      ))}
      {xt.map((v) => (
        <text key={`x${v}`} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">{v}</text>
      ))}
      <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
      {series.map((s, i) => (
        <polyline
          key={i}
          fill="none"
          stroke={s.color ?? seriesColors[i % seriesColors.length]}
          strokeWidth={1.6}
          strokeDasharray={s.dashed ? '5 4' : undefined}
          points={s.y.map((v, j) => `${sx(x[j]).toFixed(1)},${sy(v).toFixed(1)}`).join(' ')}
        />
      ))}
      {xLabel && <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">{xLabel}</text>}
      {yLabel && (
        <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">{yLabel}</text>
      )}
    </svg>
  );
}
