/**
 * Plots shared by the RSA demos: an RDM drawn as a matrix (cells for a few conditions, an image for
 * many) and a line plot with shaded bands (standard error, noise ceiling).
 */
import { useEffect, useMemo, useState } from 'react';
import { linearScale, niceTicks, seriesColors } from '../ui';
import { viridis } from '../../../lib/dsp/colormaps';

function rgb(v: number, vmin: number, vmax: number): string {
  const i = Math.max(0, Math.min(255, Math.round(((v - vmin) / (vmax - vmin || 1)) * 255)));
  return `rgb(${viridis[i * 3]},${viridis[i * 3 + 1]},${viridis[i * 3 + 2]})`;
}

/** Text colour that stays readable on a viridis cell. */
function inkFor(v: number, vmin: number, vmax: number): string {
  return (v - vmin) / (vmax - vmin || 1) > 0.6 ? '#1b1b1b' : '#ffffff';
}

/**
 * An RDM as an n × n matrix. `values` is the condensed upper triangle (row by row: (0,1), (0,2), …).
 * With `labels` (n ≤ 10) each cell is drawn and annotated; otherwise the matrix is drawn as an image
 * and `groups` marks blocks of conditions (e.g. 40 images per category).
 */
export function RdmMatrix(props: {
  n: number;
  values: ArrayLike<number>;
  labels?: string[];
  groups?: { label: string; size: number }[];
  vmin: number;
  vmax: number;
  title?: string;
  colorbarLabel?: string;
  digits?: number;
  size?: number;
  showValues?: boolean;
}) {
  const { n, values, labels, groups, vmin, vmax, title, colorbarLabel, digits = 3, size = 300, showValues = true } = props;
  const m = { top: title ? 26 : 8, left: labels || groups ? 62 : 10, right: 70, bottom: labels || groups ? 40 : 10 };
  const plot = size;
  const W = m.left + plot + m.right;
  const H = m.top + plot + m.bottom;
  const cell = plot / n;
  const at = (i: number, j: number) => {
    if (i === j) return NaN;
    const [a, b] = i < j ? [i, j] : [j, i];
    return values[a * n - (a * (a + 1)) / 2 + (b - a - 1)];
  };
  const [href, setHref] = useState<string | null>(null);
  const asImage = !labels;
  useEffect(() => {
    if (!asImage) return;
    const canvas = document.createElement('canvas');
    canvas.width = n;
    canvas.height = n;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(n, n);
    const span = vmax - vmin || 1;
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        const v = at(i, j);
        const o = (i * n + j) * 4;
        if (!Number.isFinite(v)) {
          img.data[o] = img.data[o + 1] = img.data[o + 2] = 128;
          img.data[o + 3] = 255;
          continue;
        }
        const k = Math.max(0, Math.min(255, Math.round(((v - vmin) / span) * 255)));
        img.data[o] = viridis[k * 3];
        img.data[o + 1] = viridis[k * 3 + 1];
        img.data[o + 2] = viridis[k * 3 + 2];
        img.data[o + 3] = 255;
      }
    ctx.putImageData(img, 0, 0);
    setHref(canvas.toDataURL());
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [asImage, n, values, vmin, vmax]);

  const gradId = useMemo(() => `rdm-${Math.random().toString(36).slice(2)}`, []);
  const cbY = linearScale([vmin, vmax], [m.top + plot, m.top]);
  const cbTicks = niceTicks(vmin, vmax, 4).filter((v) => v >= vmin - 1e-12 && v <= vmax + 1e-12);
  const stops = Array.from({ length: 11 }, (_, i) => ({ off: i / 10, c: rgb(vmin + (i / 10) * (vmax - vmin), vmin, vmax) }));
  const bounds: { start: number; size: number; label: string }[] = [];
  if (groups) {
    let s = 0;
    for (const g of groups) {
      bounds.push({ start: s, size: g.size, label: g.label });
      s += g.size;
    }
  }
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? 'Representational dissimilarity matrix'} style={{ maxWidth: `${W * 1.25}px` }}>
      {title && (
        <text x={m.left} y={16} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>
          {title}
        </text>
      )}
      {asImage
        ? href && <image href={href} x={m.left} y={m.top} width={plot} height={plot} preserveAspectRatio="none" style={{ imageRendering: 'pixelated' }} />
        : Array.from({ length: n }, (_, i) =>
            Array.from({ length: n }, (_, j) => {
              const v = at(i, j);
              const x = m.left + j * cell;
              const y = m.top + i * cell;
              return (
                <g key={`${i}-${j}`}>
                  <rect x={x} y={y} width={cell} height={cell} fill={Number.isFinite(v) ? rgb(v, vmin, vmax) : 'var(--bg-sunken, #8884)'} stroke="var(--bg-elev)" strokeWidth={1} />
                  {showValues && Number.isFinite(v) && (
                    <text x={x + cell / 2} y={y + cell / 2 + 4} textAnchor="middle" className="tick" style={{ fill: inkFor(v, vmin, vmax), fontSize: cell > 60 ? 12 : 10 }}>
                      {v.toFixed(digits)}
                    </text>
                  )}
                </g>
              );
            }),
          )}
      <rect x={m.left} y={m.top} width={plot} height={plot} fill="none" stroke="var(--border)" />
      {labels?.map((l, i) => (
        <g key={l}>
          <text x={m.left - 6} y={m.top + (i + 0.5) * cell + 4} textAnchor="end" className="tick">
            {l}
          </text>
          <text x={m.left + (i + 0.5) * cell} y={m.top + plot + 16} textAnchor="middle" className="tick">
            {l}
          </text>
        </g>
      ))}
      {bounds.map((b, k) => (
        <g key={b.label}>
          {k > 0 && (
            <>
              <line x1={m.left + b.start * cell} x2={m.left + b.start * cell} y1={m.top} y2={m.top + plot} stroke="var(--bg-elev)" strokeWidth={1.2} />
              <line x1={m.left} x2={m.left + plot} y1={m.top + b.start * cell} y2={m.top + b.start * cell} stroke="var(--bg-elev)" strokeWidth={1.2} />
            </>
          )}
          <text x={m.left - 6} y={m.top + (b.start + b.size / 2) * cell + 4} textAnchor="end" className="tick">
            {b.label}
          </text>
          <text x={m.left + (b.start + b.size / 2) * cell} y={m.top + plot + 16} textAnchor="middle" className="tick">
            {b.label}
          </text>
        </g>
      ))}
      <defs>
        <linearGradient id={gradId} x1="0" x2="0" y1="1" y2="0">
          {stops.map((s) => (
            <stop key={s.off} offset={s.off} stopColor={s.c} />
          ))}
        </linearGradient>
      </defs>
      <rect x={m.left + plot + 14} y={m.top} width={12} height={plot} fill={`url(#${gradId})`} stroke="var(--border)" />
      {cbTicks.map((v) => (
        <text key={v} x={m.left + plot + 30} y={cbY(v) + 4} className="tick">
          {Math.abs(v) < 1e-12 ? 0 : Number(v.toPrecision(3))}
        </text>
      ))}
      {colorbarLabel && (
        <text transform={`translate(${W - 6} ${m.top + plot / 2}) rotate(-90)`} textAnchor="middle" className="label">
          {colorbarLabel}
        </text>
      )}
    </svg>
  );
}

export interface BandSeries {
  y: ArrayLike<number>;
  /** Half-width of a shaded band around y (e.g. the standard error). */
  err?: ArrayLike<number>;
  color?: string;
  dashed?: boolean;
  width?: number;
}

/** Line plot with optional shaded bands around each line and free-standing bands (e.g. a noise ceiling). */
export function BandPlot(props: {
  x: number[];
  series: BandSeries[];
  bands?: { lo: ArrayLike<number>; hi: ArrayLike<number>; color?: string; opacity?: number }[];
  xLabel?: string;
  yLabel?: string;
  yDomain?: [number, number];
  height?: number;
  width?: number;
  vlines?: { x: number; label?: string; color?: string }[];
  spans?: { x0: number; x1: number; color?: string }[];
  zero?: boolean;
  title?: string;
}) {
  const { x, series, bands = [], xLabel, yLabel, height = 240, width = 640, vlines, spans, zero = true, title } = props;
  const W = width;
  const H = height;
  const m = { top: title ? 24 : 12, right: 14, bottom: xLabel ? 42 : 26, left: yLabel ? 62 : 44 };
  const all: number[] = [];
  for (const s of series)
    for (let i = 0; i < s.y.length; i++) {
      const e = s.err ? s.err[i] : 0;
      all.push(s.y[i] - e, s.y[i] + e);
    }
  for (const b of bands) for (let i = 0; i < b.lo.length; i++) all.push(b.lo[i], b.hi[i]);
  const fin = all.filter(Number.isFinite);
  const yDomain = props.yDomain ?? [Math.min(0, ...fin), Math.max(...fin)];
  const sx = linearScale([x[0], x[x.length - 1]], [m.left, W - m.right]);
  const syRaw = linearScale(yDomain, [H - m.bottom, m.top]);
  const sy = (v: number) => Math.max(m.top - 2, Math.min(H - m.bottom + 2, syRaw(v)));
  const yt = niceTicks(yDomain[0], yDomain[1], 4);
  const xt = niceTicks(x[0], x[x.length - 1], 6);
  const line = (y: ArrayLike<number>) => {
    let d = '';
    let pen = false;
    for (let i = 0; i < x.length; i++) {
      if (!Number.isFinite(y[i])) {
        pen = false;
        continue;
      }
      d += `${pen ? 'L' : 'M'}${sx(x[i]).toFixed(1)},${sy(y[i]).toFixed(1)}`;
      pen = true;
    }
    return d;
  };
  const area = (lo: ArrayLike<number>, hi: ArrayLike<number>) => {
    let d = '';
    for (let i = 0; i < x.length; i++) d += `${i ? 'L' : 'M'}${sx(x[i]).toFixed(1)},${sy(hi[i]).toFixed(1)}`;
    for (let i = x.length - 1; i >= 0; i--) d += `L${sx(x[i]).toFixed(1)},${sy(lo[i]).toFixed(1)}`;
    return d + 'Z';
  };
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? (yLabel && xLabel ? `${yLabel} vs ${xLabel}` : 'plot')}>
      {title && (
        <text x={m.left} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>
          {title}
        </text>
      )}
      {spans?.map((s, i) => (
        <rect key={`s${i}`} x={sx(s.x0)} y={m.top} width={Math.max(0, sx(s.x1) - sx(s.x0))} height={H - m.top - m.bottom} fill={s.color ?? 'var(--accent)'} opacity={0.1} />
      ))}
      {yt.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
            {Math.abs(v) < 1e-12 ? 0 : Number(v.toPrecision(3))}
          </text>
        </g>
      ))}
      {xt.map((v) => (
        <text key={`x${v}`} x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">
          {v}
        </text>
      ))}
      <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
      {zero && yDomain[0] < 0 && yDomain[1] > 0 && <line x1={m.left} x2={W - m.right} y1={sy(0)} y2={sy(0)} stroke="var(--text-muted)" strokeWidth={0.8} />}
      {bands.map((b, i) => (
        <path key={`b${i}`} d={area(b.lo, b.hi)} fill={b.color ?? 'var(--text-muted)'} opacity={b.opacity ?? 0.25} stroke="none" />
      ))}
      {series.map((s, i) =>
        s.err ? (
          <path
            key={`e${i}`}
            d={area(
              Float64Array.from(s.y, (v, k) => v - s.err![k]),
              Float64Array.from(s.y, (v, k) => v + s.err![k]),
            )}
            fill={s.color ?? seriesColors[i % seriesColors.length]}
            opacity={0.18}
          />
        ) : null,
      )}
      {series.map((s, i) => (
        <path key={`l${i}`} d={line(s.y)} fill="none" stroke={s.color ?? seriesColors[i % seriesColors.length]} strokeWidth={s.width ?? 1.7} strokeDasharray={s.dashed ? '5 4' : undefined} />
      ))}
      {vlines?.map((v, i) => (
        <g key={`v${i}`}>
          <line x1={sx(v.x)} x2={sx(v.x)} y1={m.top} y2={H - m.bottom} stroke={v.color ?? 'var(--text-muted)'} strokeDasharray="3 3" />
          {v.label && (
            <text x={sx(v.x) + 4} y={m.top + 10} className="tick">
              {v.label}
            </text>
          )}
        </g>
      ))}
      {xLabel && (
        <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">
          {xLabel}
        </text>
      )}
      {yLabel && (
        <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          {yLabel}
        </text>
      )}
    </svg>
  );
}

/** Index of the time sample nearest to t (s). */
export function nearestIndex(times: number[], t: number): number {
  let best = 0;
  for (let i = 1; i < times.length; i++) if (Math.abs(times[i] - t) < Math.abs(times[best] - t)) best = i;
  return best;
}
