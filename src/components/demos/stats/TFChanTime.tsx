/**
 * Channel × time map (rows: channels in a given order, columns: time) drawn as an SVG with an
 * embedded bitmap, a diverging or sequential colour map and an optional mask: cells outside it are
 * faded, and the mask's outline is drawn. Optional outline boxes mark a planted (true) effect.
 */
import { useEffect, useMemo, useState } from 'react';
import { colormaps, type ColormapName } from '../../../lib/dsp/colormaps';
import { linearScale, niceTicks } from '../ui';

export interface ChanTimeProps {
  /** values[t · nCh + c] (time-major, as MNE's times × channels). */
  values: ArrayLike<number>;
  nCh: number;
  channels: string[];
  /** Display order (channel names, top to bottom). */
  order: string[];
  /** Milliseconds, one per column. */
  times: number[];
  mask?: ArrayLike<boolean> | null;
  truth?: ArrayLike<boolean> | null;
  vmax?: number;
  symmetric?: boolean;
  colormap?: ColormapName;
  colorbarLabel?: string;
  title?: string;
  width?: number;
  height?: number;
  /** Show every k-th channel label (1 = all). */
  labelEvery?: number;
}

export default function TFChanTime(props: ChanTimeProps) {
  const { values, nCh, channels, order, times, mask, truth, symmetric = true, colormap = 'rdbu', colorbarLabel, title, labelEvery = 1 } = props;
  const W = props.width ?? 640;
  const H = props.height ?? 360;
  const m = { top: title ? 24 : 10, right: 70, bottom: 40, left: 46 };
  const plotW = W - m.left - m.right;
  const plotH = H - m.top - m.bottom;
  const nT = times.length;
  const rows = useMemo(() => order.map((n) => channels.indexOf(n)), [order, channels]);
  const nR = rows.length;

  const [vmin, vmax] = useMemo(() => {
    let a = props.vmax ?? 0;
    if (props.vmax === undefined) for (let i = 0; i < values.length; i++) a = Math.max(a, Math.abs(values[i]));
    a = a || 1;
    return symmetric ? [-a, a] : [0, a];
  }, [values, props.vmax, symmetric]);

  const [href, setHref] = useState('');
  useEffect(() => {
    const canvas = document.createElement('canvas');
    canvas.width = nT;
    canvas.height = nR;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(nT, nR);
    const map = colormaps[colormap];
    const span = vmax - vmin;
    rows.forEach((c, r) => {
      for (let t = 0; t < nT; t++) {
        const k = t * nCh + c;
        const v = values[k];
        const idx = Math.max(0, Math.min(255, Math.round(((v - vmin) / span) * 255)));
        const o = (r * nT + t) * 4;
        img.data[o] = map[idx * 3];
        img.data[o + 1] = map[idx * 3 + 1];
        img.data[o + 2] = map[idx * 3 + 2];
        img.data[o + 3] = mask && !mask[k] ? 70 : 255;
      }
    });
    ctx.putImageData(img, 0, 0);
    setHref(canvas.toDataURL());
  }, [values, mask, rows, nT, nR, nCh, vmin, vmax, colormap]);

  const cw = plotW / nT;
  const rh = plotH / nR;
  // Outline of a boolean set on the grid, as a path of cell edges.
  const outline = (set: ArrayLike<boolean> | null | undefined) => {
    if (!set) return '';
    const inSet = (r: number, t: number) => r >= 0 && r < nR && t >= 0 && t < nT && !!set[t * nCh + rows[r]];
    let d = '';
    for (let r = 0; r < nR; r++)
      for (let t = 0; t < nT; t++) {
        if (!inSet(r, t)) continue;
        const x = m.left + t * cw;
        const y = m.top + r * rh;
        if (!inSet(r - 1, t)) d += `M${x.toFixed(1)},${y.toFixed(1)}h${cw.toFixed(2)}`;
        if (!inSet(r + 1, t)) d += `M${x.toFixed(1)},${(y + rh).toFixed(1)}h${cw.toFixed(2)}`;
        if (!inSet(r, t - 1)) d += `M${x.toFixed(1)},${y.toFixed(1)}v${rh.toFixed(2)}`;
        if (!inSet(r, t + 1)) d += `M${(x + cw).toFixed(1)},${y.toFixed(1)}v${rh.toFixed(2)}`;
      }
    return d;
  };
  const maskPath = useMemo(() => outline(mask), [mask, rows, nT, nR, cw, rh]); // eslint-disable-line react-hooks/exhaustive-deps
  const truthPath = useMemo(() => outline(truth), [truth, rows, nT, nR, cw, rh]); // eslint-disable-line react-hooks/exhaustive-deps

  const dt = nT > 1 ? times[1] - times[0] : 1;
  const sx = linearScale([times[0] - dt / 2, times[nT - 1] + dt / 2], [m.left, m.left + plotW]);
  const tTicks = niceTicks(times[0], times[nT - 1], 6);
  const cbTicks = niceTicks(vmin, vmax, 6);
  const cbY = linearScale([vmin, vmax], [m.top + plotH, m.top]);
  const gradId = useMemo(() => `ct-${Math.random().toString(36).slice(2)}`, []);
  const cmap = colormaps[colormap];
  const stops = Array.from({ length: 11 }, (_, i) => {
    const k = Math.round((i / 10) * 255);
    return {
      off: i / 10,
      c: `rgb(${cmap[k * 3]},${cmap[k * 3 + 1]},${cmap[k * 3 + 2]})`,
    };
  });

  return (
    <svg className="demo-plot heatmap" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? 'Channel by time map'}>
      {title && <text x={m.left} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{title}</text>}
      <rect x={m.left} y={m.top} width={plotW} height={plotH} fill="var(--bg-elev)" />
      {href && <image href={href} x={m.left} y={m.top} width={plotW} height={plotH} preserveAspectRatio="none" style={{ imageRendering: 'pixelated' }} />}
      <rect x={m.left} y={m.top} width={plotW} height={plotH} fill="none" stroke="var(--border)" />
      {truthPath && <path d={truthPath} fill="none" stroke="var(--text)" strokeWidth={1.4} strokeDasharray="3 2" />}
      {maskPath && <path d={maskPath} fill="none" stroke="var(--text)" strokeWidth={1.1} />}
      {order.map((n, r) =>
        r % labelEvery === 0 ? (
          <text key={n} x={m.left - 4} y={m.top + (r + 0.5) * rh + 3} className="tick" textAnchor="end" style={{ fontSize: Math.min(10, rh * 0.95) }}>
            {n}
          </text>
        ) : null,
      )}
      {tTicks.map((v) => (
        <text key={`t${v}`} x={sx(v)} y={m.top + plotH + 15} className="tick" textAnchor="middle">{v}</text>
      ))}
      <text x={m.left + plotW / 2} y={H - 6} className="label" textAnchor="middle">Time (ms)</text>
      <defs>
        <linearGradient id={gradId} x1="0" y1="1" x2="0" y2="0">
          {stops.map((s) => <stop key={s.off} offset={s.off} stopColor={s.c} />)}
        </linearGradient>
      </defs>
      <rect x={W - m.right + 12} y={m.top} width={12} height={plotH} fill={`url(#${gradId})`} stroke="var(--border)" />
      {cbTicks.map((v) => (
        <text key={`c${v}`} x={W - m.right + 28} y={cbY(v) + 4} className="tick">{Math.abs(v) < 1e-12 ? 0 : v}</text>
      ))}
      {colorbarLabel && (
        <text transform={`translate(${W - 6} ${m.top + plotH / 2}) rotate(-90)`} className="label" textAnchor="middle">{colorbarLabel}</text>
      )}
    </svg>
  );
}
