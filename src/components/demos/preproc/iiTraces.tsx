/**
 * Stacked EEG traces for the preprocessing/import-inspection page, drawn like MNE's raw.plot():
 * one row per channel, each channel's mean over the window removed, traces clipped at 1.5 rows.
 */
export interface IITrace {
  name: string;
  /** Samples of the displayed window, µV. */
  y: ArrayLike<number>;
  color?: string;
  bold?: boolean;
}

export interface IIMarker {
  t: number;
  color: string;
}

export default function IITraces(props: {
  traces: IITrace[];
  t0: number;
  sfreq: number;
  /** µV between two neighbouring rows. */
  spacing: number;
  markers?: IIMarker[];
  spans?: { t0: number; t1: number; color: string }[];
  rowHeight?: number;
  width?: number;
}) {
  const { traces, t0, sfreq, spacing, markers = [], spans = [] } = props;
  const rowH = props.rowHeight ?? 15;
  const W = props.width ?? 820;
  const m = { top: 8, right: 10, bottom: 30, left: 62 };
  const H = m.top + rowH * traces.length + m.bottom;
  const n = traces[0]?.y.length ?? 0;
  const dur = n / sfreq;
  const sx = (t: number) => m.left + ((t - t0) / dur) * (W - m.left - m.right);
  const ticks: number[] = [];
  for (let t = Math.ceil(t0); t <= t0 + dur + 1e-9; t++) ticks.push(t);
  const clip = 1.5 * rowH;
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="EEG traces">
      {spans.map((s, i) => (
        <rect key={`s${i}`} x={sx(Math.max(s.t0, t0))} y={m.top} width={Math.max(0, sx(Math.min(s.t1, t0 + dur)) - sx(Math.max(s.t0, t0)))} height={rowH * traces.length} fill={s.color} opacity={0.12} />
      ))}
      {markers.map((mk, i) => (
        <line key={`m${i}`} x1={sx(mk.t)} x2={sx(mk.t)} y1={m.top} y2={m.top + rowH * traces.length} stroke={mk.color} strokeWidth={1} opacity={0.7} />
      ))}
      {traces.map((tr, r) => {
        const yc = m.top + rowH * (r + 0.5);
        let mean = 0;
        for (let i = 0; i < n; i++) mean += tr.y[i];
        mean /= n || 1;
        const k = rowH / spacing;
        let d = '';
        for (let i = 0; i < n; i++) {
          const dy = Math.max(-clip, Math.min(clip, -(tr.y[i] - mean) * k));
          d += `${i ? 'L' : 'M'}${sx(t0 + i / sfreq).toFixed(1)} ${(yc + dy).toFixed(1)}`;
        }
        return (
          <g key={tr.name}>
            <text x={m.left - 6} y={yc + 3.5} textAnchor="end" className="label" style={{ fontSize: 10, fontWeight: tr.bold ? 700 : 400, fill: tr.color ?? 'var(--text-muted)' }}>
              {tr.name}
            </text>
            <path d={d} fill="none" stroke={tr.color ?? 'var(--text)'} strokeWidth={tr.bold ? 1.1 : 0.7} />
          </g>
        );
      })}
      <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} stroke="var(--border)" />
      {ticks.map((t) => (
        <g key={t}>
          <line x1={sx(t)} x2={sx(t)} y1={H - m.bottom} y2={H - m.bottom + 4} stroke="var(--text-muted)" />
          <text x={sx(t)} y={H - m.bottom + 15} textAnchor="middle" className="label">
            {t}
          </text>
        </g>
      ))}
      <text x={(m.left + W - m.right) / 2} y={H - 3} textAnchor="middle" className="label">
        Time in the excerpt (s)
      </text>
      {/* scale bar */}
      <line x1={W - m.right - 2} x2={W - m.right - 2} y1={m.top + 2} y2={m.top + 2 + rowH} stroke="var(--text)" strokeWidth={1.5} />
      <text x={W - m.right - 6} y={m.top + 2 + rowH * 0.75} textAnchor="end" className="label" style={{ fontSize: 9 }}>
        {spacing} µV
      </text>
    </svg>
  );
}
