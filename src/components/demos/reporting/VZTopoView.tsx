/**
 * A topographic map drawn from a vzTopo grid: bitmap, head outline, electrodes, optional contour
 * lines and a colour bar. Shared by the visualization page's demos.
 */
import { useEffect, useMemo, useState } from 'react';
import { niceTicks } from '../ui';
import { contourSegments, type TopoLayout } from './vzTopo';

export default function VZTopoView(props: {
  layout: TopoLayout;
  grid: Float64Array;
  /** RGB lookup table (256 entries). */
  lut: Uint8ClampedArray;
  vmin: number;
  vmax: number;
  unit?: string;
  /** Electrode values shown as coloured dots instead of black ones. */
  dotValues?: ArrayLike<number>;
  names?: string[];
  highlight?: string[];
  showNames?: boolean;
  contours?: number[];
  title?: string;
  colorbar?: boolean;
  width?: number;
}) {
  const { layout, grid, lut, vmin, vmax, unit = 'µV', dotValues, names, highlight = [], showNames = false, contours, title, colorbar = true } = props;
  const n = layout.n;
  const [href, setHref] = useState('');
  useEffect(() => {
    const canvas = document.createElement('canvas');
    canvas.width = n;
    canvas.height = n;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(n, n);
    const span = vmax - vmin || 1;
    for (let i = 0; i < n * n; i++) {
      const v = grid[i];
      const o = i * 4;
      if (!Number.isFinite(v)) continue;
      const k = Math.max(0, Math.min(255, Math.round(((v - vmin) / span) * 255)));
      img.data[o] = lut[k * 3];
      img.data[o + 1] = lut[k * 3 + 1];
      img.data[o + 2] = lut[k * 3 + 2];
      img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    setHref(canvas.toDataURL());
  }, [grid, lut, vmin, vmax, n]);

  const W = props.width ?? 340;
  const top = title ? 22 : 6;
  const size = W - (colorbar ? 76 : 12);
  const H = top + size + 22;
  const x0 = 6;
  const y0 = top;
  const s = size / (2 * layout.half);
  const cx = x0 + size / 2;
  const cy = y0 + size / 2;
  const sx = (x: number) => cx + x * s;
  const sy = (y: number) => cy - y * s;
  const R = layout.head * s;
  const px = size / (n - 1);
  const segs = useMemo(() => (contours ?? []).flatMap((lv) => contourSegments(grid, n, lv).map((g) => ({ g, neg: lv < 0, zero: Math.abs(lv) < 1e-12 }))), [contours, grid, n]);
  const gradId = useMemo(() => `vzt-${Math.random().toString(36).slice(2)}`, []);
  const clipId = `${gradId}-c`;
  const stops = Array.from({ length: 17 }, (_, i) => {
    const k = Math.round((i / 16) * 255);
    return { off: i / 16, c: `rgb(${lut[k * 3]},${lut[k * 3 + 1]},${lut[k * 3 + 2]})` };
  });
  const cbX = x0 + size + 14;
  const cbTop = y0 + size * 0.12;
  const cbH = size * 0.76;
  const ticks = niceTicks(vmin, vmax, 5);
  const color = (v: number) => {
    const k = Math.max(0, Math.min(255, Math.round(((v - vmin) / (vmax - vmin || 1)) * 255)));
    return `rgb(${lut[k * 3]},${lut[k * 3 + 1]},${lut[k * 3 + 2]})`;
  };

  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? 'Topographic map'}>
      {title && <text x={x0} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{title}</text>}
      <defs>
        <clipPath id={clipId}>
          <rect x={x0 - px / 2} y={y0 - px / 2} width={size + px} height={size + px} />
        </clipPath>
        <linearGradient id={gradId} x1="0" y1="1" x2="0" y2="0">
          {stops.map((st) => <stop key={st.off} offset={st.off} stopColor={st.c} />)}
        </linearGradient>
      </defs>
      {href && <image href={href} x={x0 - px / 2} y={y0 - px / 2} width={size + px} height={size + px} style={{ imageRendering: 'auto' }} />}
      <g clipPath={`url(#${clipId})`}>
        {segs.map(({ g, neg, zero }, i) => (
          <line
            key={i}
            x1={x0 + g[0] * px}
            y1={y0 + g[1] * px}
            x2={x0 + g[2] * px}
            y2={y0 + g[3] * px}
            stroke="var(--fig-ink)"
            strokeWidth={zero ? 1.1 : 0.7}
            strokeDasharray={neg ? '2.5 2' : undefined}
            opacity={0.75}
          />
        ))}
      </g>
      <circle cx={cx} cy={cy} r={R} fill="none" stroke="var(--fig-ink)" strokeWidth={1.4} />
      <path d={`M${cx - 9},${cy - R + 1.5} L${cx},${cy - R - 11} L${cx + 9},${cy - R + 1.5}`} fill="none" stroke="var(--fig-ink)" strokeWidth={1.4} />
      <path d={`M${cx - R},${cy - 11} q-8,11 0,22`} fill="none" stroke="var(--fig-ink)" strokeWidth={1.4} />
      <path d={`M${cx + R},${cy - 11} q8,11 0,22`} fill="none" stroke="var(--fig-ink)" strokeWidth={1.4} />
      {layout.pos.map(([x, y], j) => {
        const hl = names ? highlight.includes(names[j]) : false;
        const dv = dotValues ? dotValues[j] : undefined;
        return (
          <g key={j}>
            <circle
              cx={sx(x)}
              cy={sy(y)}
              r={dv !== undefined ? 5 : hl ? 3.6 : 1.7}
              fill={dv !== undefined ? color(dv) : hl ? 'var(--bg-elev)' : 'var(--fig-ink)'}
              stroke={dv !== undefined || hl ? 'var(--fig-ink)' : 'none'}
              strokeWidth={1}
              opacity={dv !== undefined || hl ? 1 : 0.7}
            />
            {names && (showNames || hl) && (
              <text x={sx(x)} y={sy(y) - 6} className="tick" textAnchor="middle" style={{ fontSize: 9, fontWeight: hl ? 700 : 400, fill: '#111', paintOrder: 'stroke', stroke: 'rgba(255,255,255,0.85)', strokeWidth: 2.5 }}>{names[j]}</text>
            )}
          </g>
        );
      })}
      {colorbar && (
        <g>
          <rect x={cbX} y={cbTop} width={11} height={cbH} fill={`url(#${gradId})`} stroke="var(--border)" />
          {ticks.map((t) => (
            <text key={t} x={cbX + 15} y={cbTop + cbH * (1 - (t - vmin) / (vmax - vmin || 1)) + 4} className="tick">{t}</text>
          ))}
          <text x={cbX + 5} y={cbTop - 7} className="tick" textAnchor="middle">{unit}</text>
        </g>
      )}
      <text x={cx} y={H - 5} className="tick" textAnchor="middle">seen from above · nose at the top</text>
    </svg>
  );
}
