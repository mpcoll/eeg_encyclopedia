/**
 * Comodulogram plot: phase frequency on x, amplitude frequency on y, one cell per pair.
 * data[i][j] = value at ampFreqs[i], phaseFreqs[j]. NaN cells (not computed, or an amplitude band
 * too wide for that phase frequency) are left blank.
 */
import { useEffect, useId, useMemo, useState } from 'react';
import { colormaps } from '../../../lib/dsp/colormaps';
import { linearScale, niceTicks } from '../ui';

export default function PacComodPlot(props: {
  data: ArrayLike<number>[];
  phaseFreqs: number[];
  ampFreqs: number[];
  vmin?: number;
  vmax?: number;
  colorbarLabel?: string;
  title?: string;
  /** A marked cell (e.g. the true coupling). */
  marker?: { fp: number; fa: number; label?: string };
  busy?: boolean;
  width?: number;
  height?: number;
}) {
  const { data, phaseFreqs, ampFreqs, colorbarLabel, title, marker, busy } = props;
  const W = props.width ?? 420;
  const H = props.height ?? 300;
  const m = { top: title ? 24 : 10, right: 70, bottom: 40, left: 50 };
  const plotW = W - m.left - m.right;
  const plotH = H - m.top - m.bottom;
  const nP = phaseFreqs.length;
  const nA = ampFreqs.length;

  const [vmin, vmax] = useMemo(() => {
    let hi = -Infinity;
    let lo = Infinity;
    for (const row of data)
      for (let j = 0; j < row.length; j++)
        if (Number.isFinite(row[j])) {
          hi = Math.max(hi, row[j]);
          lo = Math.min(lo, row[j]);
        }
    if (!Number.isFinite(hi)) return [0, 1];
    return [props.vmin ?? lo, Math.max(props.vmax ?? hi, (props.vmin ?? lo) + 1e-12)];
  }, [data, props.vmin, props.vmax]);

  const [href, setHref] = useState('');
  useEffect(() => {
    const canvas = document.createElement('canvas');
    canvas.width = nP;
    canvas.height = nA;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(nP, nA);
    const map = colormaps.viridis;
    const span = vmax - vmin || 1;
    for (let i = 0; i < nA; i++)
      for (let j = 0; j < nP; j++) {
        const v = data[i][j];
        const o = ((nA - 1 - i) * nP + j) * 4;
        if (!Number.isFinite(v)) {
          img.data[o + 3] = 0;
          continue;
        }
        const k = Math.max(0, Math.min(255, Math.round(((v - vmin) / span) * 255)));
        img.data[o] = map[k * 3];
        img.data[o + 1] = map[k * 3 + 1];
        img.data[o + 2] = map[k * 3 + 2];
        img.data[o + 3] = 255;
      }
    ctx.putImageData(img, 0, 0);
    setHref(canvas.toDataURL());
  }, [data, nP, nA, vmin, vmax]);

  // Cell centres are evenly spaced; each cell spans half a step on either side.
  const dP = nP > 1 ? phaseFreqs[1] - phaseFreqs[0] : 1;
  const dA = nA > 1 ? ampFreqs[1] - ampFreqs[0] : 1;
  const sx = linearScale([phaseFreqs[0] - dP / 2, phaseFreqs[nP - 1] + dP / 2], [m.left, m.left + plotW]);
  const sy = linearScale([ampFreqs[0] - dA / 2, ampFreqs[nA - 1] + dA / 2], [m.top + plotH, m.top]);
  const xTicks = phaseFreqs.filter((f) => f % 2 === 0);
  const yTicks = niceTicks(ampFreqs[0], ampFreqs[nA - 1], 5);
  const cbY = linearScale([vmin, vmax], [m.top + plotH, m.top]);
  const cbTicks = niceTicks(vmin, vmax, 4);
  // useId: the same on the server and the client, so the ids survive hydration.
  const gradId = `pcb-${useId().replace(/[^a-zA-Z0-9]/g, '')}`;
  const clipId = `${gradId}-clip`;
  const cmap = colormaps.viridis;
  const stops = Array.from({ length: 11 }, (_, i) => {
    const k = Math.round((i / 10) * 255);
    return { off: i / 10, c: `rgb(${cmap[k * 3]},${cmap[k * 3 + 1]},${cmap[k * 3 + 2]})` };
  });

  return (
    <svg className="demo-plot heatmap" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? 'Comodulogram'}>
      {title && (
        <text x={m.left} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>
          {title}
        </text>
      )}
      <defs>
        <clipPath id={clipId}>
          <rect x={m.left} y={m.top} width={plotW} height={plotH} />
        </clipPath>
        <linearGradient id={gradId} x1="0" y1="1" x2="0" y2="0">
          {stops.map((s) => (
            <stop key={s.off} offset={s.off} stopColor={s.c} />
          ))}
        </linearGradient>
      </defs>
      <rect x={m.left} y={m.top} width={plotW} height={plotH} fill="var(--bg-muted)" />
      {href && <image href={href} x={m.left} y={m.top} width={plotW} height={plotH} preserveAspectRatio="none" style={{ imageRendering: 'pixelated' }} />}
      <rect x={m.left} y={m.top} width={plotW} height={plotH} fill="none" stroke="var(--border)" />
      {marker && (
        <g className="truth">
          <rect x={sx(marker.fp - dP / 2)} y={sy(marker.fa + dA / 2)} width={sx(marker.fp + dP / 2) - sx(marker.fp - dP / 2)} height={sy(marker.fa - dA / 2) - sy(marker.fa + dA / 2)} />
          {marker.label && (
            <text x={sx(marker.fp + dP / 2) + 3} y={sy(marker.fa) + 4}>
              {marker.label}
            </text>
          )}
        </g>
      )}
      {busy && (
        <text x={m.left + plotW - 6} y={m.top + 14} textAnchor="end" className="tick" style={{ fill: 'var(--text)', paintOrder: 'stroke', stroke: 'var(--bg-elev)', strokeWidth: 3 }}>
          computing…
        </text>
      )}
      {xTicks.map((f) => (
        <text key={`x${f}`} x={sx(f)} y={m.top + plotH + 15} className="tick" textAnchor="middle">
          {f}
        </text>
      ))}
      {yTicks.map((f) => (
        <text key={`y${f}`} x={m.left - 6} y={sy(f) + 4} className="tick" textAnchor="end">
          {f}
        </text>
      ))}
      <text x={m.left + plotW / 2} y={H - 6} className="label" textAnchor="middle">
        Phase frequency (Hz)
      </text>
      <text transform={`translate(13 ${m.top + plotH / 2}) rotate(-90)`} className="label" textAnchor="middle">
        Amplitude frequency (Hz)
      </text>
      <rect x={W - m.right + 12} y={m.top} width={11} height={plotH} fill={`url(#${gradId})`} stroke="var(--border)" />
      {cbTicks.map((v) => (
        <text key={`c${v}`} x={W - m.right + 27} y={cbY(v) + 4} className="tick">
          {Math.abs(v) < 1e-12 ? 0 : v}
        </text>
      ))}
      {colorbarLabel && (
        <text transform={`translate(${W - 5} ${m.top + plotH / 2}) rotate(-90)`} className="label" textAnchor="middle">
          {colorbarLabel}
        </text>
      )}
    </svg>
  );
}
