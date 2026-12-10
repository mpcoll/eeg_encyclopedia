/** Stacked multichannel traces (one row per channel, several overlaid versions per row), for the artifact pages. */
import { niceTicks } from '../ui';

export interface TraceLayer {
  label: string;
  color: string;
  /** rows[channel] = samples (µV), already cut to the displayed window. */
  rows: ArrayLike<number>[];
  dashed?: boolean;
  width?: number;
  opacity?: number;
}

export function StackedTraces(props: {
  channels: string[];
  layers: TraceLayer[];
  /** Time of the first sample (s) and sampling rate. */
  t0: number;
  sfreq: number;
  /** µV between adjacent baselines. */
  spacing: number;
  height?: number;
  width?: number;
  title?: string;
  /** Shaded time intervals (s). */
  spans?: { t0: number; t1: number; color?: string; label?: string }[];
  vlines?: { t: number; label?: string }[];
  /** Length of the scale bar, µV. */
  scaleUv?: number;
}) {
  const { channels, layers, t0, sfreq, spacing, title, spans, vlines } = props;
  const W = props.width ?? 640;
  const H = props.height ?? Math.max(160, 28 + channels.length * 34 + 30);
  const m = { top: title ? 24 : 10, right: 12, bottom: 30, left: 52 };
  const n = layers[0]?.rows[0]?.length ?? 0;
  const t1 = t0 + (n - 1) / sfreq;
  const sx = (t: number) => m.left + ((t - t0) / (t1 - t0 || 1)) * (W - m.left - m.right);
  const rowH = (H - m.top - m.bottom) / channels.length;
  const k = rowH / spacing; // px per µV
  const base = (c: number) => m.top + rowH * (c + 0.5);
  const clampY = (y: number) => Math.max(m.top - 4, Math.min(H - m.bottom + 4, y));
  const path = (row: ArrayLike<number>, c: number) => {
    let d = '';
    const step = Math.max(1, Math.floor(row.length / 900));
    for (let j = 0; j < row.length; j += step) {
      const v = row[j];
      if (!Number.isFinite(v)) continue;
      d += `${d ? 'L' : 'M'}${sx(t0 + j / sfreq).toFixed(1)},${clampY(base(c) - v * k).toFixed(1)}`;
    }
    return d;
  };
  const xt = niceTicks(t0, t1, 6);
  const scale = props.scaleUv ?? spacing;
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? 'EEG traces'}>
      {title && (
        <text x={m.left} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>
          {title}
        </text>
      )}
      {spans?.map((s, i) => (
        <g key={`s${i}`}>
          <rect x={sx(Math.max(t0, s.t0))} y={m.top} width={Math.max(0, sx(Math.min(t1, s.t1)) - sx(Math.max(t0, s.t0)))} height={H - m.top - m.bottom} fill={s.color ?? 'var(--c-pitfall)'} opacity={0.1} />
          {s.label && (
            <text x={sx(Math.max(t0, s.t0)) + 3} y={m.top + 10} className="tick">
              {s.label}
            </text>
          )}
        </g>
      ))}
      {channels.map((ch, c) => (
        <g key={ch}>
          <line x1={m.left} x2={W - m.right} y1={base(c)} y2={base(c)} className="grid" />
          <text x={m.left - 6} y={base(c) + 4} className="tick" textAnchor="end">
            {ch}
          </text>
        </g>
      ))}
      {vlines?.map((v, i) => (
        <g key={`v${i}`}>
          <line x1={sx(v.t)} x2={sx(v.t)} y1={m.top} y2={H - m.bottom} stroke="var(--text-muted)" strokeDasharray="3 3" />
          {v.label && (
            <text x={sx(v.t) + 3} y={H - m.bottom - 4} className="tick">
              {v.label}
            </text>
          )}
        </g>
      ))}
      {layers.map((L, li) => (
        <g key={li} opacity={L.opacity ?? 1}>
          {L.rows.map((row, c) => (
            <path key={c} d={path(row, c)} fill="none" stroke={L.color} strokeWidth={L.width ?? 1.3} strokeDasharray={L.dashed ? '4 3' : undefined} />
          ))}
        </g>
      ))}
      {xt.map((t) => (
        <text key={t} x={sx(t)} y={H - m.bottom + 15} className="tick" textAnchor="middle">
          {t}
        </text>
      ))}
      <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
      <text x={(m.left + W - m.right) / 2} y={H - 4} className="label" textAnchor="middle">
        Time (s)
      </text>
      {/* scale bar */}
      <line x1={W - m.right - 2} x2={W - m.right - 2} y1={m.top + 2} y2={m.top + 2 + scale * k} stroke="var(--text)" strokeWidth={2} />
      <text x={W - m.right - 6} y={m.top + 2 + (scale * k) / 2 + 4} className="tick" textAnchor="end">
        {scale} µV
      </text>
    </svg>
  );
}

/** A small legend row. */
export function Legend(props: { items: { label: string; color: string; dashed?: boolean }[] }) {
  return (
    <div className="demo-legend" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem 1rem', fontSize: '0.82rem', margin: '0.2rem 0 0.4rem' }}>
      {props.items.map((it) => (
        <span key={it.label} style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
          <svg width="22" height="8" aria-hidden="true">
            <line x1="1" x2="21" y1="4" y2="4" stroke={it.color} strokeWidth="2" strokeDasharray={it.dashed ? '4 3' : undefined} />
          </svg>
          {it.label}
        </span>
      ))}
    </div>
  );
}
