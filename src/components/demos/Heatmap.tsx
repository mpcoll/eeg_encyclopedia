/**
 * Time-frequency heatmap rendered as an SVG with an embedded bitmap.
 * Rows are frequencies (bottom = lowest); the y axis is log-scaled when the
 * frequencies are log-spaced (rows are drawn evenly by index either way).
 */
import { useEffect, useId, useMemo, useState } from 'react';
import { colormaps, type ColormapName } from '../../lib/dsp/colormaps';
import { linearScale, niceTicks, px } from './ui';

export interface Rect {
  t0: number;
  t1: number;
  f0: number;
  f1: number;
  label?: string;
}

export interface HeatmapProps {
  /** data[f][t] */
  data: ArrayLike<number>[];
  times: ArrayLike<number>;
  freqs: number[];
  colormap?: ColormapName;
  vmin?: number;
  vmax?: number;
  /** Symmetric colour limits around zero (for baseline-normalized data). */
  symmetric?: boolean;
  colorbarLabel?: string;
  /** Ground-truth boxes drawn as outlines. */
  truth?: Rect[];
  /** Per-frequency time (s) affected by edges, shaded at both ends. */
  edgeSeconds?: number[];
  /** Vertical marker lines (s). */
  markers?: { t: number; label?: string }[];
  /** Horizontal guide lines (Hz). */
  hlines?: { f: number; label?: string }[];
  height?: number;
  title?: string;
  /** Width of the drawing coordinate system; use ~420 for maps shown side by side. */
  width?: number;
}

export default function Heatmap(props: HeatmapProps) {
  const { data, times, freqs, colormap = 'viridis', symmetric = false, colorbarLabel, truth, edgeSeconds, markers, hlines, height = 300, title } = props;
  const W = props.width ?? 640;
  const H = height;
  const m = { top: title ? 24 : 10, right: 74, bottom: 40, left: 52 };
  const plotW = W - m.left - m.right;
  const plotH = H - m.top - m.bottom;
  const nT = times.length;
  const nF = freqs.length;
  const tmin = times[0];
  const tmax = times[nT - 1];

  const [vmin, vmax] = useMemo(() => {
    if (props.vmin !== undefined && props.vmax !== undefined) return [props.vmin, props.vmax];
    let lo = Infinity;
    let hi = -Infinity;
    for (const row of data) for (let i = 0; i < row.length; i++) {
      const v = row[i];
      if (isFinite(v)) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
    if (symmetric) {
      const a = Math.max(Math.abs(lo), Math.abs(hi));
      return [-a, a];
    }
    return [props.vmin ?? lo, props.vmax ?? hi];
  }, [data, props.vmin, props.vmax, symmetric]);

  // Render the bitmap to a data URL (client only).
  const [href, setHref] = useState<string>('');
  useEffect(() => {
    const canvas = document.createElement('canvas');
    canvas.width = nT;
    canvas.height = nF;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(nT, nF);
    const map = colormaps[colormap];
    const span = vmax - vmin || 1;
    for (let fi = 0; fi < nF; fi++) {
      const row = data[fi];
      const y = nF - 1 - fi;
      for (let t = 0; t < nT; t++) {
        const idx = Math.max(0, Math.min(255, Math.round(((row[t] - vmin) / span) * 255)));
        const o = (y * nT + t) * 4;
        img.data[o] = map[idx * 3];
        img.data[o + 1] = map[idx * 3 + 1];
        img.data[o + 2] = map[idx * 3 + 2];
        img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    setHref(canvas.toDataURL());
  }, [data, nT, nF, colormap, vmin, vmax]);

  const sxR = linearScale([tmin, tmax], [m.left, m.left + plotW]);
  const sx = (v: number) => px(sxR(v));
  const isLog = nF > 2 && Math.abs(freqs[2] / freqs[1] - freqs[1] / freqs[0]) < 1e-6;
  const fToY = (f: number) => {
    const a = isLog
      ? (Math.log(f) - Math.log(freqs[0])) / (Math.log(freqs[nF - 1]) - Math.log(freqs[0]))
      : (f - freqs[0]) / (freqs[nF - 1] - freqs[0]);
    // Row centres span half a row inside the image on each side.
    const rowH = plotH / nF;
    return px(m.top + plotH - rowH / 2 - a * (plotH - rowH));
  };
  const fTicks = isLog
    ? [1, 2, 4, 6, 8, 10, 15, 20, 30, 40, 60, 80, 100, 150].filter((f) => f >= freqs[0] - 1e-9 && f <= freqs[nF - 1] + 1e-9)
    : niceTicks(freqs[0], freqs[nF - 1], 5);
  const tTicks = niceTicks(tmin, tmax, 7);

  const cbTicks = niceTicks(vmin, vmax, 4);
  const cbYR = linearScale([vmin, vmax], [m.top + plotH, m.top]);
  const cbY = (v: number) => px(cbYR(v));
  const gradId = `cb-${useId().replace(/[^a-zA-Z0-9]/g, '')}`;
  const cmap = colormaps[colormap];
  const stops = Array.from({ length: 11 }, (_, i) => {
    const k = Math.round((i / 10) * 255);
    return { off: i / 10, c: `rgb(${cmap[k * 3]},${cmap[k * 3 + 1]},${cmap[k * 3 + 2]})` };
  });

  const clampT = (t: number) => Math.max(tmin, Math.min(tmax, t));

  return (
    <svg className="demo-plot heatmap" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? 'Time-frequency map'}>
      {title && <text x={m.left} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{title}</text>}
      {href && <image href={href} x={m.left} y={m.top} width={plotW} height={plotH} preserveAspectRatio="none" style={{ imageRendering: 'auto' }} />}
      <rect x={m.left} y={m.top} width={plotW} height={plotH} fill="none" stroke="var(--border)" />

      {edgeSeconds && (
        <path
          className="edge-zone"
          d={(() => {
            const rowH = plotH / nF;
            let left = '';
            let right = '';
            freqs.forEach((_, fi) => {
              const y0 = m.top + plotH - (fi + 1) * rowH;
              const e = Math.min(edgeSeconds[fi], (tmax - tmin) / 2);
              const xl = sx(tmin + e);
              const xr = sx(tmax - e);
              left += `M${m.left} ${y0}H${xl}V${y0 + rowH}H${m.left}Z`;
              right += `M${xr} ${y0}H${m.left + plotW}V${y0 + rowH}H${xr}Z`;
            });
            return left + right;
          })()}
        />
      )}

      {truth?.map((r, i) => {
        const x0 = sx(clampT(r.t0));
        const x1 = sx(clampT(r.t1));
        const y0 = fToY(Math.min(r.f1, freqs[nF - 1]));
        const y1 = fToY(Math.max(r.f0, freqs[0]));
        return (
          <g key={i} className="truth">
            <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} />
            {r.label && <text x={x1 + 3} y={y0 + 10}>{r.label}</text>}
          </g>
        );
      })}

      {hlines?.map((h, i) => (
        <g key={`h${i}`} className="guide">
          <line x1={m.left} x2={m.left + plotW} y1={fToY(h.f)} y2={fToY(h.f)} />
          {h.label && <text x={m.left + 4} y={fToY(h.f) - 4}>{h.label}</text>}
        </g>
      ))}
      {markers?.map((mk, i) => (
        <g key={`m${i}`} className="guide">
          <line x1={sx(mk.t)} x2={sx(mk.t)} y1={m.top} y2={m.top + plotH} />
          {mk.label && <text x={sx(mk.t) + 4} y={m.top + 12}>{mk.label}</text>}
        </g>
      ))}

      {tTicks.map((v) => (
        <text key={`t${v}`} x={sx(v)} y={m.top + plotH + 15} className="tick" textAnchor="middle">{v}</text>
      ))}
      {fTicks.map((f) => (
        <text key={`f${f}`} x={m.left - 6} y={fToY(f) + 4} className="tick" textAnchor="end">{f}</text>
      ))}
      <text x={m.left + plotW / 2} y={H - 6} className="label" textAnchor="middle">Time (s)</text>
      <text transform={`translate(14 ${m.top + plotH / 2}) rotate(-90)`} className="label" textAnchor="middle">Frequency (Hz)</text>

      <defs>
        <linearGradient id={gradId} x1="0" y1="1" x2="0" y2="0">
          {stops.map((s) => <stop key={s.off} offset={s.off} stopColor={s.c} />)}
        </linearGradient>
      </defs>
      <rect x={W - m.right + 14} y={m.top} width={12} height={plotH} fill={`url(#${gradId})`} stroke="var(--border)" />
      {cbTicks.map((v) => (
        <text key={`c${v}`} x={W - m.right + 30} y={cbY(v) + 4} className="tick">{Math.abs(v) < 1e-12 ? 0 : v}</text>
      ))}
      {colorbarLabel && (
        <text transform={`translate(${W - 6} ${m.top + plotH / 2}) rotate(-90)`} className="label" textAnchor="middle">{colorbarLabel}</text>
      )}
    </svg>
  );
}
