/** Small shared pieces for the regression demos: a wrapping segmented control, a design-matrix
 * image and a legend. */
import { useMemo, type ReactNode } from 'react';

export function WrapSeg<T extends string>(props: { label?: string; options: { value: T; label: string }[]; value: T; onChange: (v: T) => void }) {
  return (
    <div style={{ maxWidth: '100%' }}>
      {props.label && <div className="demo-sub">{props.label}</div>}
      <div className="demo-seg" role="group" aria-label={props.label} style={{ flexWrap: 'wrap', maxWidth: '100%' }}>
        {props.options.map((o) => (
          <button key={o.value} type="button" aria-pressed={o.value === props.value} onClick={() => props.onChange(o.value)}>
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}

export function Legend(props: { items: { label: string; color: string; dashed?: boolean }[] }) {
  return (
    <div className="demo-legend">
      {props.items.map((it) => (
        <span
          key={it.label}
          style={{
            ['--sw' as string]: it.dashed ? `repeating-linear-gradient(90deg, ${it.color} 0 5px, transparent 5px 8px)` : it.color,
          }}
        >
          {it.label}
        </span>
      ))}
    </div>
  );
}

/**
 * The design matrix as an image: one row per observation (trials, subsampled to at most `maxRows`),
 * one column per predictor; each column scaled to its own maximum absolute value (orange positive,
 * blue negative, white zero).
 */
export function DesignImage(props: { X: ArrayLike<number>; n: number; p: number; names: string[]; maxRows?: number; rowLabel?: string; height?: number }) {
  const { X, n, p, names, maxRows = 160, rowLabel = 'trials', height = 220 } = props;
  const rows = Math.min(n, maxRows);
  const scale = useMemo(() => {
    const s = new Array(p).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) s[j] = Math.max(s[j], Math.abs(X[i * p + j]));
    return s;
  }, [X, n, p]);
  const W = 260;
  const top = 70;
  const left = 34;
  const cw = (W - left - 6) / p;
  const rh = (height - top - 6) / rows;
  const cells: ReactNode[] = [];
  for (let r = 0; r < rows; r++) {
    const i = Math.floor((r * n) / rows);
    for (let j = 0; j < p; j++) {
      const v = scale[j] > 0 ? X[i * p + j] / scale[j] : 0;
      const a = Math.min(1, Math.abs(v));
      const col = v >= 0 ? 'var(--fig-pos)' : 'var(--fig-neg)';
      cells.push(<rect key={`${r}-${j}`} x={left + j * cw} y={top + r * rh} width={cw + 0.4} height={rh + 0.4} fill={col} fillOpacity={a} />);
    }
  }
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${height}`} role="img" aria-label={`Design matrix: ${n} ${rowLabel} by ${p} predictors`} style={{ maxWidth: 320 }}>
      <rect x={left} y={top} width={W - left - 6} height={height - top - 6} fill="var(--bg-elev, #fff)" stroke="var(--border)" />
      {cells}
      {names.map((nm, j) => (
        <text key={nm} transform={`translate(${left + (j + 0.5) * cw + 4} ${top - 4}) rotate(-50)`} className="tick" textAnchor="start" style={{ fontSize: 10 }}>
          {nm.length > 22 ? `${nm.slice(0, 21)}…` : nm}
        </text>
      ))}
      <text transform={`translate(14 ${(top + height) / 2}) rotate(-90)`} className="label" textAnchor="middle">
        {n} {rowLabel}
      </text>
    </svg>
  );
}

/** Peak (max or min) of a waveform inside a time window (s). */
export function peakIn(x: ArrayLike<number>, times: ArrayLike<number>, t0: number, t1: number, sign: 1 | -1 = 1): { value: number; time: number } {
  let k = -1;
  for (let i = 0; i < x.length; i++) if (times[i] >= t0 - 1e-9 && times[i] <= t1 + 1e-9 && (k < 0 || sign * x[i] > sign * x[k])) k = i;
  return { value: k >= 0 ? x[k] : NaN, time: k >= 0 ? times[k] : NaN };
}
