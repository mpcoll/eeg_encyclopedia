/**
 * Shared UI primitives for interactive demos (sliders, simple SVG plots).
 * Keep demos visually consistent by building them from these pieces.
 */
import { useId } from 'react';
import { useWidth, wrapWords } from './plotFit';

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
/**
 * A screen coordinate rounded to 0.01: server and browser can differ in the last digits of the same
 * computation, which React reports as a hydration mismatch; for pixel positions only.
 */
export const px = (v: number) => Math.round(v * 100) / 100;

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

/**
 * Where to put the labels of vertical markers: on the right of the line, or on its left near the right
 * edge, each in the first row (from the top) where it does not run into a label already placed.
 * Widths are estimated for the 11 px tick font.
 */
export function markerLayout<T extends { x: number; label?: string }>(markers: T[], sx: (v: number) => number, left: number, right: number) {
  const rows: [number, number][][] = [];
  return markers.map((d) => {
    const x = sx(d.x);
    const w = (d.label?.length ?? 0) * 6.2 + 4;
    const end = x + 4 + w > right;
    const a = end ? Math.max(left, x - 4 - w) : x + 4;
    const b = a + w;
    let row = rows.findIndex((r) => r.every(([a0, b0]) => b < a0 - 4 || a > b0 + 4));
    if (row < 0) row = rows.push([]) - 1;
    if (d.label) rows[row].push([a, b]);
    return { d, x, row, end };
  });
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

/** Log-axis ticks that fit `px` units: 1, 2 and 5 per decade when there is room, else powers of ten only. */
function thinLogTicks(ticks: number[], px: number): number[] {
  if (ticks.length <= px / 42) return ticks;
  const decades = ticks.filter((v) => Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-9);
  return decades.length >= 2 ? decades : ticks;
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
  // Drawn at the width it is shown at when that is narrower (a phone), so that its text keeps its size;
  // never wider than asked, so desktop layouts are unchanged.
  const [ref, W] = useWidth<SVGSVGElement>(Math.min(260, width), width, width);
  const titleLines = title ? wrapWords(title, Math.max(20, Math.floor((W - 40) / 6.8))) : [];
  const extra = Math.max(0, titleLines.length - 1) * 14;
  // Axis labels longer than the plot wrap onto a second line (12 px text, ~6.6 units a character).
  const xLabelLines = xLabel ? wrapWords(xLabel, Math.max(16, Math.floor((W - 70) / 6.6))) : [];
  const xExtra = Math.max(0, xLabelLines.length - 1) * 14;
  const H = height + extra + xExtra;
  const yLabelLines = yLabel ? wrapWords(yLabel, Math.max(12, Math.floor((H - 16) / 6.6))) : [];
  const yExtra = Math.max(0, yLabelLines.length - 1) * 14;
  const m = { top: title ? 24 + extra : 12, right: 14, bottom: xLabel ? 42 + xExtra : 26, left: yLabel ? 56 + yExtra : 40 };
  const xDomain = props.xDomain ?? (xLog ? [x.find((v) => v > 0) ?? 1, x[x.length - 1]] : [x[0], x[x.length - 1]]);
  const allY = series.flatMap((s) => s.y).filter(Number.isFinite);
  const yDomain = props.yDomain ?? [Math.min(...allY), Math.max(...allY)];
  const sxLin = linearScale(xLog ? [Math.log10(xDomain[0]), Math.log10(xDomain[1])] : xDomain, [m.left, W - m.right]);
  const sx0 = xLog ? (v: number) => sxLin(Math.log10(Math.max(v, 1e-12))) : sxLin;
  const sx = (v: number) => px(Math.max(m.left, Math.min(W - m.right, sx0(v))));
  const syRaw = linearScale(yDomain, [H - m.bottom, m.top]);
  // Clamp so out-of-range values don't draw outside the plot.
  const sy = (v: number) => px(Math.max(m.top - 2, Math.min(H - m.bottom + 2, syRaw(v))));
  const plotW = W - m.left - m.right;
  const spanRows = spans?.some((s) => s.label) ? 1 : 0; // vertical-line labels go below span labels
  const xt = xLog ? thinLogTicks(logTicks(xDomain[0], xDomain[1]), plotW) : niceTicks(xDomain[0], xDomain[1], Math.max(3, Math.min(6, Math.round(plotW / 60))));
  const yt = niceTicks(yDomain[0], yDomain[1], 4);

  return (
    <svg ref={ref} className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? (yLabel && xLabel ? `${yLabel} vs ${xLabel}` : 'plot')}>
      {titleLines.map((line, i) => (
        <text key={`t${i}`} x={m.left} y={15 + i * 14} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{line}</text>
      ))}
      {spans?.map((s, i) => (
        <g key={`s${i}`}>
          <rect x={sx(s.x0)} y={m.top} width={Math.max(0, sx(s.x1) - sx(s.x0))} height={H - m.top - m.bottom} fill={s.color ?? 'var(--accent)'} opacity={0.12} />
          {s.label && (() => {
            const half = (s.label.length * 6.2) / 2;
            const cx = Math.max(m.left + half, Math.min(W - m.right - half, (sx(s.x0) + sx(s.x1)) / 2));
            return <text x={cx} y={m.top + 12} className="tick" textAnchor="middle">{s.label}</text>;
          })()}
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
      {vlines &&
        markerLayout(vlines, sx, m.left, W - m.right).map(({ d: v, x, row, end }, i) => (
          <g key={`v${i}`}>
            <line x1={x} x2={x} y1={m.top} y2={H - m.bottom} stroke={v.color ?? 'var(--text-muted)'} strokeDasharray="3 3" />
            {v.label && (
              <text x={end ? x - 4 : x + 4} y={m.top + 10 + (row + spanRows) * 12} className="tick" textAnchor={end ? 'end' : 'start'}>
                {v.label}
              </text>
            )}
          </g>
        ))}
      {dots?.map((d, i) => (
        <circle key={`d${i}`} cx={sx(d.x)} cy={sy(d.y)} r={4} fill={d.color ?? 'var(--c-pitfall)'} stroke="var(--bg-elev)" strokeWidth={1.5} />
      ))}
      {xLabelLines.map((line, i) => (
        <text key={`xl${i}`} x={(m.left + W - m.right) / 2} y={H - 6 - (xLabelLines.length - 1 - i) * 14} className="label" textAnchor="middle">{line}</text>
      ))}
      {yLabelLines.map((line, i) => (
        <text key={`yl${i}`} transform={`translate(${14 + i * 14} ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">{line}</text>
      ))}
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
