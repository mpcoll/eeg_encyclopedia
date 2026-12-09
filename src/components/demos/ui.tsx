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

/** Ticks for a logarithmic axis: 1, 2 and 5 times powers of ten inside [min, max] (min > 0). */
export function logTicks(min: number, max: number): number[] {
  const ticks: number[] = [];
  for (let e = Math.floor(Math.log10(min)); e <= Math.ceil(Math.log10(max)); e++)
    for (const m of [1, 2, 5]) {
      const v = Number((m * 10 ** e).toPrecision(6));
      if (v >= min * (1 - 1e-9) && v <= max * (1 + 1e-9)) ticks.push(v);
    }
  return ticks;
}

/* ---------- Line plot ---------- */
/** SVG path through the points, with gaps where y is NaN. */
function linePath(x: number[], y: ArrayLike<number>, sx: (v: number) => number, sy: (v: number) => number): string {
  let d = '';
  let pen = false;
  for (let j = 0; j < y.length; j++) {
    const v = y[j];
    if (!Number.isFinite(v)) {
      pen = false;
      continue;
    }
    d += `${pen ? 'L' : 'M'}${sx(x[j]).toFixed(1)},${sy(v).toFixed(1)}`;
    pen = true;
  }
  return d;
}

export const seriesColors = ['var(--accent)', 'var(--c-pitfall)', 'var(--c-decide)', 'var(--c-choose)', 'var(--c-math)'];

export function LinePlot(props: {
  x: number[];
  series: { y: number[]; label?: string; color?: string; dashed?: boolean }[];
  xLabel?: string;
  yLabel?: string;
  yDomain?: [number, number];
  xDomain?: [number, number];
  height?: number;
  /** Shaded x-intervals, e.g. a FWHM. */
  spans?: { x0: number; x1: number; label?: string; color?: string }[];
  /** Vertical reference lines. */
  vlines?: { x: number; label?: string; color?: string }[];
  /** Highlighted points. */
  dots?: { x: number; y: number; color?: string }[];
  title?: string;
  /** Width of the drawing coordinate system; use ~400 for plots shown side by side. */
  width?: number;
  /** Logarithmic x axis (e.g. frequency in a log-log spectrum); points with x <= 0 are skipped. */
  xLog?: boolean;
}) {
  const { x, xLabel, yLabel, height = 240, spans, vlines, dots, title, width = 640, xLog = false } = props;
  const series = xLog ? props.series.map((s) => ({ ...s, y: s.y.map((v, j) => (x[j] > 0 ? v : NaN)) })) : props.series;
  const W = width;
  const H = height;
  const m = { top: title ? 24 : 12, right: 14, bottom: xLabel ? 42 : 26, left: yLabel ? 56 : 40 };
  const xDomain = props.xDomain ?? (xLog ? [x.find((v) => v > 0) ?? 1, x[x.length - 1]] : [x[0], x[x.length - 1]]);
  const allY = series.flatMap((s) => s.y).filter(Number.isFinite);
  const yDomain = props.yDomain ?? [Math.min(...allY), Math.max(...allY)];
  const sxLin = linearScale(xLog ? [Math.log10(xDomain[0]), Math.log10(xDomain[1])] : xDomain, [m.left, W - m.right]);
  const sx0 = xLog ? (v: number) => sxLin(Math.log10(Math.max(v, 1e-12))) : sxLin;
  const sx = (v: number) => Math.max(m.left, Math.min(W - m.right, sx0(v)));
  const syRaw = linearScale(yDomain, [H - m.bottom, m.top]);
  // Clamp so out-of-range values don't draw outside the plot.
  const sy = (v: number) => Math.max(m.top - 2, Math.min(H - m.bottom + 2, syRaw(v)));
  const xt = xLog ? logTicks(xDomain[0], xDomain[1]) : niceTicks(xDomain[0], xDomain[1], 6);
  const yt = niceTicks(yDomain[0], yDomain[1], 4);

  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? (yLabel && xLabel ? `${yLabel} vs ${xLabel}` : 'plot')}>
      {title && <text x={m.left} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{title}</text>}
      {spans?.map((s, i) => (
        <g key={`s${i}`}>
          <rect x={sx(s.x0)} y={m.top} width={Math.max(0, sx(s.x1) - sx(s.x0))} height={H - m.top - m.bottom} fill={s.color ?? 'var(--accent)'} opacity={0.12} />
          {s.label && <text x={(sx(s.x0) + sx(s.x1)) / 2} y={m.top + 12} className="tick" textAnchor="middle">{s.label}</text>}
        </g>
      ))}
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
        <path
          key={i}
          fill="none"
          stroke={s.color ?? seriesColors[i % seriesColors.length]}
          strokeWidth={1.6}
          strokeDasharray={s.dashed ? '5 4' : undefined}
          d={linePath(x, s.y, sx, sy)}
        />
      ))}
      {vlines?.map((v, i) => (
        <g key={`v${i}`}>
          <line x1={sx(v.x)} x2={sx(v.x)} y1={m.top} y2={H - m.bottom} stroke={v.color ?? 'var(--text-muted)'} strokeDasharray="3 3" />
          {v.label && <text x={sx(v.x) + 4} y={m.top + 10} className="tick">{v.label}</text>}
        </g>
      ))}
      {dots?.map((d, i) => (
        <circle key={`d${i}`} cx={sx(d.x)} cy={sy(d.y)} r={4} fill={d.color ?? 'var(--c-pitfall)'} stroke="var(--bg-elev)" strokeWidth={1.5} />
      ))}
      {xLabel && <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">{xLabel}</text>}
      {yLabel && (
        <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">{yLabel}</text>
      )}
    </svg>
  );
}

/* ---------- Segmented control & checkbox ---------- */
export function Segmented<T extends string>(props: { label?: string; options: { value: T; label: string }[]; value: T; onChange: (v: T) => void }) {
  return (
    <div>
      {props.label && <div className="demo-sub">{props.label}</div>}
      <div className="demo-seg" role="group" aria-label={props.label}>
        {props.options.map((o) => (
          <button key={o.value} type="button" aria-pressed={o.value === props.value} onClick={() => props.onChange(o.value)}>
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}

export function Checkbox(props: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="demo-check">
      <input type="checkbox" checked={props.checked} onChange={(e) => props.onChange(e.target.checked)} />
      {props.label}
    </label>
  );
}

export function fmt(v: number, digits = 2): string {
  return Number.isFinite(v) ? Number(v.toPrecision(digits + 1)).toString() : '–';
}
