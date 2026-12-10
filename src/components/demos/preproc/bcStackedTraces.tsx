/**
 * Multichannel EEG traces stacked vertically, like a scroll plot (used on the bad-channels and
 * artifact-gallery pages). Each trace is drawn around its own baseline; the scale bar gives µV.
 */
import { useId } from 'react';
import { linearScale, niceTicks } from '../ui';

export interface Trace {
  name: string;
  y: ArrayLike<number>;
  color?: string;
  /** Draw the label in bold and the trace thicker. */
  highlight?: boolean;
  /** Draw the trace faded (e.g. an excluded channel). */
  muted?: boolean;
}

export default function StackedTraces(props: {
  times: ArrayLike<number>;
  traces: Trace[];
  /** µV between neighbouring baselines. */
  spacing: number;
  xDomain?: [number, number];
  xLabel?: string;
  rowHeight?: number;
  width?: number;
  title?: string;
  /** Shaded time intervals. */
  spans?: { x0: number; x1: number; color?: string; label?: string }[];
  vlines?: { x: number; color?: string; label?: string }[];
  /** Plot every k-th sample (for long traces). */
  step?: number;
}) {
  const { times, traces, spacing, rowHeight = 26, width = 640, title, spans, vlines, step = 1 } = props;
  const clipId = `bc-clip-${useId().replace(/[^a-zA-Z0-9]/g, '')}`;
  const xDomain = props.xDomain ?? [times[0], times[times.length - 1]];
  const m = { top: title ? 24 : 10, right: 56, bottom: props.xLabel ? 40 : 24, left: 46 };
  const H = m.top + m.bottom + rowHeight * traces.length;
  const W = width;
  const sx = linearScale(xDomain, [m.left, W - m.right]);
  const pxPerUv = rowHeight / spacing;
  const clampTop = m.top - 4;
  const clampBot = H - m.bottom + 4;
  const xt = niceTicks(xDomain[0], xDomain[1], 6);
  const bar = niceTicks(0, spacing, 2)[1] ?? spacing;

  const paths = traces.map((tr, r) => {
    const base = m.top + rowHeight * (r + 0.5);
    let d = '';
    let pen = false;
    for (let j = 0; j < tr.y.length; j += step) {
      const t = times[j];
      if (t < xDomain[0] || t > xDomain[1]) continue;
      const v = tr.y[j];
      if (!Number.isFinite(v)) {
        pen = false;
        continue;
      }
      const y = Math.max(clampTop, Math.min(clampBot, base - v * pxPerUv));
      d += `${pen ? 'L' : 'M'}${sx(t).toFixed(1)},${y.toFixed(1)}`;
      pen = true;
    }
    return { d, base };
  });

  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? 'EEG traces'}>
      {title && <text x={m.left} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{title}</text>}
      <defs>
        <clipPath id={clipId}>
          <rect x={m.left} y={clampTop} width={W - m.left - m.right} height={clampBot - clampTop} />
        </clipPath>
      </defs>
      {spans?.map((s, i) => (
        <g key={`s${i}`}>
          <rect x={sx(s.x0)} y={m.top} width={Math.max(0, sx(s.x1) - sx(s.x0))} height={H - m.top - m.bottom} fill={s.color ?? 'var(--accent)'} opacity={0.12} />
          {s.label && <text x={(sx(s.x0) + sx(s.x1)) / 2} y={m.top - 2} className="tick" textAnchor="middle">{s.label}</text>}
        </g>
      ))}
      {xt.map((v) => (
        <g key={`x${v}`}>
          <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} className="grid" />
          <text x={sx(v)} y={H - m.bottom + 16} className="tick" textAnchor="middle">{v}</text>
        </g>
      ))}
      {vlines?.map((v, i) => (
        <g key={`v${i}`}>
          <line x1={sx(v.x)} x2={sx(v.x)} y1={m.top} y2={H - m.bottom} stroke={v.color ?? 'var(--text-muted)'} strokeDasharray="3 3" />
          {v.label && <text x={sx(v.x) + 3} y={m.top + 9} className="tick">{v.label}</text>}
        </g>
      ))}
      <g clipPath={`url(#${clipId})`}>
        {traces.map((tr, r) => (
          <path
            key={tr.name}
            d={paths[r].d}
            fill="none"
            stroke={tr.color ?? 'var(--text)'}
            strokeWidth={tr.highlight ? 1.5 : 1}
            opacity={tr.muted ? 0.35 : 1}
          />
        ))}
      </g>
      {traces.map((tr, r) => (
        <text
          key={`l${tr.name}`}
          x={m.left - 6}
          y={paths[r].base + 4}
          className="tick"
          textAnchor="end"
          style={{ fontWeight: tr.highlight ? 700 : 400, fill: tr.highlight ? (tr.color ?? 'var(--text)') : undefined }}
        >
          {tr.name}
        </text>
      ))}
      {/* scale bar */}
      <line x1={W - m.right + 16} x2={W - m.right + 16} y1={m.top + 4} y2={m.top + 4 + bar * pxPerUv} stroke="var(--text)" strokeWidth={2} />
      <text x={W - m.right + 21} y={m.top + 8 + (bar * pxPerUv) / 2} className="tick">{bar} µV</text>
      <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
      {props.xLabel && <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">{props.xLabel}</text>}
    </svg>
  );
}
