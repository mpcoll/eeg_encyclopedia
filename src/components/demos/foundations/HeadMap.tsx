/**
 * Scalp map of a potential defined on a sphere, seen from above (azimuthal equidistant projection
 * centred on the vertex; front at the top, right on the right). The head outline is drawn at 90° from
 * the vertex; the map extends to MAX_ANGLE so that low electrodes (TP9/TP10, Iz) are included.
 */
import { useEffect, useId, useMemo, useState } from 'react';
import { colormaps } from '../../../lib/dsp/colormaps';
import { niceTicks } from '../ui';
import type { Vec3 } from '../../../lib/dsp/sphereEEG';

export const MAX_ANGLE = (120 * Math.PI) / 180;
export const GRID = 91;

/** Unit vectors of the map pixels (null outside the disk), row-major, top row = front. */
export function gridPoints(): (Vec3 | null)[] {
  const pts: (Vec3 | null)[] = [];
  for (let iy = 0; iy < GRID; iy++)
    for (let ix = 0; ix < GRID; ix++) {
      const sx = (ix / (GRID - 1)) * 2 - 1;
      const sy = 1 - (iy / (GRID - 1)) * 2;
      const rho = Math.hypot(sx, sy);
      if (rho > 1) {
        pts.push(null);
        continue;
      }
      const th = rho * MAX_ANGLE;
      const s = rho > 0 ? Math.sin(th) / rho : 0;
      pts.push([sx * s, sy * s, Math.cos(th)]);
    }
  return pts;
}

/** Screen position (in units of the disk radius) of a unit vector. */
export function project(u: Vec3): [number, number] {
  const th = Math.acos(Math.max(-1, Math.min(1, u[2])));
  const h = Math.hypot(u[0], u[1]);
  const rho = th / MAX_ANGLE;
  return h > 0 ? [(u[0] / h) * rho, (u[1] / h) * rho] : [0, 0];
}

export default function HeadMap(props: {
  /** Values at gridPoints() (NaN outside). */
  values: Float64Array;
  /** Symmetric colour limit (same units as values). */
  vmax: number;
  unit: string;
  electrodes: { u: Vec3; name: string; label?: boolean; highlight?: boolean }[];
  title?: string;
}) {
  const { values, vmax, unit, electrodes, title } = props;
  const [href, setHref] = useState('');
  useEffect(() => {
    const canvas = document.createElement('canvas');
    canvas.width = GRID;
    canvas.height = GRID;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(GRID, GRID);
    const map = colormaps.rdbu;
    for (let i = 0; i < GRID * GRID; i++) {
      const v = values[i];
      const o = i * 4;
      if (!Number.isFinite(v)) {
        img.data[o + 3] = 0;
        continue;
      }
      const k = Math.max(0, Math.min(255, Math.round(((v + vmax) / (2 * vmax || 1)) * 255)));
      img.data[o] = map[k * 3];
      img.data[o + 1] = map[k * 3 + 1];
      img.data[o + 2] = map[k * 3 + 2];
      img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    setHref(canvas.toDataURL());
  }, [values, vmax]);

  const H = title ? 300 : 280;
  const top = title ? 22 : 4;
  const R = 130;
  const cx = 140;
  const cy = top + 4 + R;
  const head = R * (90 / 120);
  const xy = (u: Vec3) => {
    const [px, py] = project(u);
    return [cx + px * R, cy - py * R];
  };
  const gradId = `hm-${useId().replace(/[^a-zA-Z0-9]/g, '')}`;
  const cmap = colormaps.rdbu;
  const stops = Array.from({ length: 11 }, (_, i) => {
    const k = Math.round((i / 10) * 255);
    return { off: i / 10, c: `rgb(${cmap[k * 3]},${cmap[k * 3 + 1]},${cmap[k * 3 + 2]})` };
  });
  const ticks = niceTicks(-vmax, vmax, 6);
  // The colour bar sits right of the head, as far right as its longest tick label allows; very long
  // labels widen the drawing rather than run off it.
  const labelW = Math.max(...ticks.map((t) => String(t).length)) * 6.6;
  const W = Math.max(360, cx + R + 30 + labelW);
  const cbX = Math.max(cx + R + 8, W - 20 - labelW);
  const cbTop = cy - R * 0.85;
  const cbH = R * 1.7;

  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? 'Scalp map'}>
      {title && <text x={10} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{title}</text>}
      {href && <image href={href} x={cx - R} y={cy - R} width={2 * R} height={2 * R} style={{ imageRendering: 'auto' }} />}
      <circle cx={cx} cy={cy} r={R} fill="none" stroke="var(--border)" strokeDasharray="2 3" />
      {/* head outline, nose and ears at 90° from the vertex */}
      <circle cx={cx} cy={cy} r={head} fill="none" stroke="var(--text)" strokeWidth={1.5} />
      <path d={`M${cx - 9},${cy - head + 1} L${cx},${cy - head - 12} L${cx + 9},${cy - head + 1}`} fill="none" stroke="var(--text)" strokeWidth={1.5} />
      <path d={`M${cx - head},${cy - 12} q-9,12 0,24`} fill="none" stroke="var(--text)" strokeWidth={1.5} />
      <path d={`M${cx + head},${cy - 12} q9,12 0,24`} fill="none" stroke="var(--text)" strokeWidth={1.5} />
      {electrodes.map((e) => {
        const [x, y] = xy(e.u);
        return (
          <g key={e.name}>
            <circle cx={x} cy={y} r={e.highlight ? 4 : 1.6} fill={e.highlight ? 'var(--bg-elev)' : 'var(--text)'} stroke={e.highlight ? 'var(--text)' : 'none'} strokeWidth={1.5} opacity={e.highlight ? 1 : 0.6} />
            {(e.label || e.highlight) && (
              <text x={x} y={y - 6} className="tick" textAnchor="middle" style={{ fontWeight: e.highlight ? 700 : 400 }}>{e.name}</text>
            )}
          </g>
        );
      })}
      <defs>
        <linearGradient id={gradId} x1="0" y1="1" x2="0" y2="0">
          {stops.map((s) => <stop key={s.off} offset={s.off} stopColor={s.c} />)}
        </linearGradient>
      </defs>
      <rect x={cbX} y={cbTop} width={12} height={cbH} fill={`url(#${gradId})`} stroke="var(--border)" />
      {ticks.map((t) => {
        const y = cbTop + cbH * (1 - (t + vmax) / (2 * vmax || 1));
        return (
          <text key={t} x={cbX + 16} y={y + 4} className="tick">{t}</text>
        );
      })}
      {/* Centred over the bar, or moved left as far as a long unit needs to stay inside the drawing. */}
      <text x={Math.min(cbX + 6, W - 4 - (unit.length * 6.2) / 2)} y={cbTop - 8} className="tick" textAnchor="middle">{unit}</text>
      <text x={cx} y={H - 4} className="tick" textAnchor="middle">seen from above · front at the top</text>
    </svg>
  );
}
