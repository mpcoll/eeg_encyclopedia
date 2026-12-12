/**
 * Plots for the single-trial-models and temporal-response-functions demos: a line plot with
 * faint background lines and shaded bands, a dot plot of per-participant estimates, and a
 * canvas image (ERP image, matrices).
 */
import { useEffect, useRef } from 'react';
import { linearScale, niceTicks, px } from '../ui';

function path(x: ArrayLike<number>, y: ArrayLike<number>, sx: (v: number) => number, sy: (v: number) => number) {
  let d = '';
  let pen = false;
  for (let j = 0; j < y.length; j++) {
    if (!Number.isFinite(y[j])) {
      pen = false;
      continue;
    }
    d += `${pen ? 'L' : 'M'}${sx(x[j]).toFixed(1)},${sy(y[j]).toFixed(1)}`;
    pen = true;
  }
  return d;
}

export interface BandSeries {
  y: ArrayLike<number>;
  color: string;
  dashed?: boolean;
  width?: number;
}

export function BandPlot(props: {
  x: ArrayLike<number>;
  series: BandSeries[];
  faint?: ArrayLike<number>[];
  faintColor?: string;
  bands?: { lo: ArrayLike<number>; hi: ArrayLike<number>; color: string }[];
  yDomain?: [number, number];
  xLabel?: string;
  yLabel?: string;
  height?: number;
  width?: number;
  vlines?: { x: number; label?: string }[];
  spans?: { x0: number; x1: number }[];
  zero?: boolean;
  label?: string;
}) {
  const { x, height = 240, width = 640, xLabel, yLabel } = props;
  const W = width;
  const H = height;
  const m = { top: 12, right: 14, bottom: xLabel ? 42 : 26, left: yLabel ? 56 : 40 };
  const all: number[] = [];
  for (const s of props.series) for (let i = 0; i < s.y.length; i++) all.push(s.y[i]);
  for (const b of props.bands ?? []) for (let i = 0; i < b.lo.length; i++) all.push(b.lo[i], b.hi[i]);
  const fin = all.filter(Number.isFinite);
  const yd = props.yDomain ?? [Math.min(...fin), Math.max(...fin)];
  const sxR = linearScale([x[0], x[x.length - 1]], [m.left, W - m.right]);
  const sx = (v: number) => px(sxR(v));
  const syR = linearScale(yd, [H - m.bottom, m.top]);
  const sy = (v: number) => px(Math.max(m.top - 2, Math.min(H - m.bottom + 2, syR(v))));
  const xt = niceTicks(x[0], x[x.length - 1], 6);
  const yt = niceTicks(yd[0], yd[1], 4);
  // Vertical-line labels: right of the line, or left of it near the right edge; a label that would
  // touch one already placed goes one row lower.
  const placed: { x0: number; x1: number; row: number }[] = [];
  const vlabels = (props.vlines ?? []).map((v) => {
    if (!v.label) return null;
    const w = v.label.length * 6.2;
    const lx = sx(v.x);
    const end = lx + 4 + w > W - 2;
    const x0 = end ? lx - 4 - w : lx + 4;
    let row = 0;
    while (placed.some((p) => p.row === row && x0 < p.x1 + 3 && x0 + w > p.x0 - 3)) row++;
    placed.push({ x0, x1: x0 + w, row });
    return { x: end ? lx - 4 : lx + 4, y: m.top + 10 + row * 12, anchor: end ? ('end' as const) : ('start' as const) };
  });
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={props.label ?? `${yLabel ?? ''} vs ${xLabel ?? ''}`}>
      {props.spans?.map((s, i) => (
        <rect key={`s${i}`} x={sx(s.x0)} y={m.top} width={Math.max(0, sx(s.x1) - sx(s.x0))} height={H - m.top - m.bottom} fill="var(--text-muted)" opacity={0.12} />
      ))}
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
      {props.zero && yd[0] < 0 && yd[1] > 0 && <line x1={m.left} x2={W - m.right} y1={sy(0)} y2={sy(0)} stroke="var(--text-muted)" strokeWidth={0.8} />}
      {props.faint?.map((y, i) => (
        <path key={`f${i}`} d={path(x, y, sx, sy)} fill="none" stroke={props.faintColor ?? 'var(--text-muted)'} strokeWidth={0.7} opacity={0.35} />
      ))}
      {props.bands?.map((b, i) => {
        let d = '';
        for (let j = 0; j < b.lo.length; j++) d += `${j ? 'L' : 'M'}${sx(x[j]).toFixed(1)},${sy(b.hi[j]).toFixed(1)}`;
        for (let j = b.lo.length - 1; j >= 0; j--) d += `L${sx(x[j]).toFixed(1)},${sy(b.lo[j]).toFixed(1)}`;
        return <path key={`b${i}`} d={d + 'Z'} fill={b.color} opacity={0.2} stroke="none" />;
      })}
      {props.series.map((s, i) => (
        <path key={i} d={path(x, s.y, sx, sy)} fill="none" stroke={s.color} strokeWidth={s.width ?? 1.8} strokeDasharray={s.dashed ? '5 4' : undefined} />
      ))}
      {props.vlines?.map((v, i) => (
        <g key={`v${i}`}>
          <line x1={sx(v.x)} x2={sx(v.x)} y1={m.top} y2={H - m.bottom} stroke="var(--text-muted)" strokeDasharray="3 3" />
          {vlabels[i] && (
            <text x={vlabels[i]!.x} y={vlabels[i]!.y} className="tick" textAnchor={vlabels[i]!.anchor}>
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

/** Diverging colour (blue – white – orange) for v in [−1, 1]; reads well in light and dark themes. */
export function diverging(v: number): [number, number, number] {
  const t = Math.max(-1, Math.min(1, v));
  const pos: [number, number, number] = [214, 96, 31];
  const neg: [number, number, number] = [44, 110, 190];
  const mid: [number, number, number] = [246, 246, 246];
  const c = t >= 0 ? pos : neg;
  const a = Math.abs(t);
  return [mid[0] + (c[0] - mid[0]) * a, mid[1] + (c[1] - mid[1]) * a, mid[2] + (c[2] - mid[2]) * a];
}

/**
 * Image of a matrix (rows × cols, row 0 at the top) on a canvas stretched to the given box, with an
 * optional overlay line (one x value per row, in column units) and axis labels drawn in SVG.
 */
export function MatrixImage(props: {
  rows: Float64Array[];
  vmax: number;
  xRange: [number, number];
  overlay?: number[];
  xLabel?: string;
  yLabel?: string;
  height?: number;
  width?: number;
  vlines?: number[];
  label: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { rows, vmax, xRange, height = 260, width = 640 } = props;
  const nR = rows.length;
  const nC = rows[0]?.length ?? 0;
  useEffect(() => {
    const cv = ref.current;
    if (!cv || !nR) return;
    cv.width = nC;
    cv.height = nR;
    const ctx = cv.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(nC, nR);
    for (let r = 0; r < nR; r++)
      for (let c = 0; c < nC; c++) {
        const [R, G, B] = diverging(rows[r][c] / vmax);
        const k = (r * nC + c) * 4;
        img.data[k] = R;
        img.data[k + 1] = G;
        img.data[k + 2] = B;
        img.data[k + 3] = 255;
      }
    ctx.putImageData(img, 0, 0);
  }, [rows, vmax, nR, nC]);
  const m = { top: 8, right: 14, bottom: props.xLabel ? 42 : 26, left: props.yLabel ? 56 : 40 };
  const pw = width - m.left - m.right;
  const ph = height - m.top - m.bottom;
  const sx = linearScale(xRange, [m.left, m.left + pw]);
  const xt = niceTicks(xRange[0], xRange[1], 6);
  return (
    <div style={{ position: 'relative', width: '100%', aspectRatio: `${width} / ${height}` }}>
      <canvas
        ref={ref}
        aria-hidden="true"
        style={{
          position: 'absolute',
          left: `${(m.left / width) * 100}%`,
          top: `${(m.top / height) * 100}%`,
          width: `${(pw / width) * 100}%`,
          height: `${(ph / height) * 100}%`,
          imageRendering: 'auto',
        }}
      />
      <svg className="demo-plot" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={props.label} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}>
        <rect x={m.left} y={m.top} width={pw} height={ph} fill="none" stroke="var(--border)" />
        {xt.map((v) => (
          <text key={v} x={sx(v)} y={height - m.bottom + 16} className="tick" textAnchor="middle">
            {v}
          </text>
        ))}
        {props.vlines?.map((v) => <line key={v} x1={sx(v)} x2={sx(v)} y1={m.top} y2={m.top + ph} stroke="var(--text)" strokeDasharray="3 3" opacity={0.6} />)}
        {props.overlay && (
          <path
            d={props.overlay.map((v, r) => `${r ? 'L' : 'M'}${sx(v).toFixed(1)},${(m.top + ((r + 0.5) / nR) * ph).toFixed(1)}`).join('')}
            fill="none"
            stroke="var(--text)"
            strokeWidth={1.6}
          />
        )}
        {props.xLabel && (
          <text x={m.left + pw / 2} y={height - 6} className="label" textAnchor="middle">
            {props.xLabel}
          </text>
        )}
        {props.yLabel && (
          <text transform={`translate(14 ${m.top + ph / 2}) rotate(-90)`} className="label" textAnchor="middle">
            {props.yLabel}
          </text>
        )}
      </svg>
    </div>
  );
}

/** Dot plot: one column per unit, several estimates per unit, optional horizontal reference lines. */
export function DotColumns(props: {
  values: { y: number[]; color: string; hollow?: boolean; r?: number }[];
  hlines?: { y: number; color: string; dashed?: boolean }[];
  yDomain: [number, number];
  yLabel?: string;
  xLabel?: string;
  height?: number;
  width?: number;
  label: string;
}) {
  const { height = 240, width = 640, yDomain } = props;
  const n = props.values[0]?.y.length ?? 0;
  const m = { top: 12, right: 14, bottom: props.xLabel ? 34 : 14, left: props.yLabel ? 56 : 40 };
  const sx = (i: number) => m.left + ((i + 0.5) / n) * (width - m.left - m.right);
  const syR = linearScale(yDomain, [height - m.bottom, m.top]);
  const sy = (v: number) => Math.max(m.top, Math.min(height - m.bottom, syR(v)));
  const yt = niceTicks(yDomain[0], yDomain[1], 4);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={props.label}>
      {yt.map((v) => (
        <g key={v}>
          <line x1={m.left} x2={width - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">
            {v}
          </text>
        </g>
      ))}
      {yDomain[0] < 0 && yDomain[1] > 0 && <line x1={m.left} x2={width - m.right} y1={sy(0)} y2={sy(0)} stroke="var(--text-muted)" strokeWidth={0.8} />}
      {props.hlines?.map((h, i) => (
        <line key={`h${i}`} x1={m.left} x2={width - m.right} y1={sy(h.y)} y2={sy(h.y)} stroke={h.color} strokeWidth={1.6} strokeDasharray={h.dashed ? '6 4' : undefined} />
      ))}
      {Array.from({ length: n }, (_, i) => {
        const ys = props.values.map((v) => v.y[i]).filter(Number.isFinite);
        return ys.length > 1 ? <line key={`c${i}`} x1={sx(i)} x2={sx(i)} y1={sy(Math.min(...ys))} y2={sy(Math.max(...ys))} stroke="var(--text-muted)" strokeWidth={0.8} opacity={0.6} /> : null;
      })}
      {props.values.map((v, k) =>
        v.y.map((y, i) =>
          Number.isFinite(y) ? (
            <circle key={`${k}-${i}`} cx={sx(i)} cy={sy(y)} r={v.r ?? 3.2} fill={v.hollow ? 'var(--bg-elev)' : v.color} stroke={v.color} strokeWidth={1.4} />
          ) : null,
        ),
      )}
      {props.xLabel && (
        <text x={(m.left + width - m.right) / 2} y={height - 8} className="label" textAnchor="middle">
          {props.xLabel}
        </text>
      )}
      {props.yLabel && (
        <text transform={`translate(14 ${(m.top + height - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">
          {props.yLabel}
        </text>
      )}
    </svg>
  );
}
