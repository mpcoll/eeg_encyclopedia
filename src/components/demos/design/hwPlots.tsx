/** A small log-log line plot for spectra and impedance sweeps (the shared LinePlot has a linear y axis). */
import { linearScale } from '../ui';

export interface LogSeries {
  y: ArrayLike<number>;
  label?: string;
  color?: string;
  dashed?: boolean;
  width?: number;
  /** Optional band (e.g. interquartile range) drawn as a shaded area. */
  lo?: ArrayLike<number>;
  hi?: ArrayLike<number>;
}

const fmtTick = (v: number) => {
  if (v >= 1000) return `${v / 1000}k`;
  if (v >= 1) return String(v);
  return String(Number(v.toPrecision(1)));
};

function decadeTicks(lo: number, hi: number): number[] {
  const out: number[] = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
    const v = 10 ** e;
    if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v);
  }
  return out;
}

export function LogLogPlot(props: {
  x: ArrayLike<number>;
  series: LogSeries[];
  xDomain: [number, number];
  yDomain: [number, number];
  xLabel?: string;
  yLabel?: string;
  width?: number;
  height?: number;
  /** Linear x axis instead of log. */
  xLinear?: boolean;
  vlines?: { x: number; label?: string; color?: string }[];
  dots?: { x: number; y: number; color?: string; label?: string }[];
  xTicks?: number[];
  ariaLabel?: string;
}) {
  const W = props.width ?? 640;
  const H = props.height ?? 260;
  const m = { top: 12, right: 14, bottom: props.xLabel ? 42 : 26, left: props.yLabel ? 62 : 44 };
  const lx = (v: number) => (props.xLinear ? v : Math.log10(v));
  const sx0 = linearScale([lx(props.xDomain[0]), lx(props.xDomain[1])], [m.left, W - m.right]);
  const sy0 = linearScale([Math.log10(props.yDomain[0]), Math.log10(props.yDomain[1])], [H - m.bottom, m.top]);
  const sx = (v: number) => sx0(lx(v));
  const sy = (v: number) => Math.max(m.top - 1, Math.min(H - m.bottom + 1, sy0(Math.log10(Math.max(v, 1e-30)))));
  const inX = (v: number) => v >= props.xDomain[0] && v <= props.xDomain[1] && (props.xLinear || v > 0);
  const xt = props.xTicks ?? (props.xLinear ? [] : decadeTicks(props.xDomain[0], props.xDomain[1]));
  const yt = decadeTicks(props.yDomain[0], props.yDomain[1]);
  const path = (y: ArrayLike<number>) => {
    let d = '';
    let pen = false;
    for (let i = 0; i < props.x.length; i++) {
      const xv = props.x[i];
      const yv = y[i];
      if (!inX(xv) || !Number.isFinite(yv) || yv <= 0) {
        pen = false;
        continue;
      }
      d += `${pen ? 'L' : 'M'}${sx(xv).toFixed(1)},${sy(yv).toFixed(1)}`;
      pen = true;
    }
    return d;
  };
  const band = (lo: ArrayLike<number>, hi: ArrayLike<number>) => {
    const idx: number[] = [];
    for (let i = 0; i < props.x.length; i++) if (inX(props.x[i]) && lo[i] > 0 && hi[i] > 0) idx.push(i);
    if (!idx.length) return '';
    const top = idx.map((i, k) => `${k ? 'L' : 'M'}${sx(props.x[i]).toFixed(1)},${sy(hi[i]).toFixed(1)}`).join('');
    const bot = idx
      .slice()
      .reverse()
      .map((i) => `L${sx(props.x[i]).toFixed(1)},${sy(lo[i]).toFixed(1)}`)
      .join('');
    return `${top}${bot}Z`;
  };
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={props.ariaLabel ?? `${props.yLabel ?? 'y'} vs ${props.xLabel ?? 'x'}, log scales`}>
      {yt.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} textAnchor="end" className="tick">{fmtTick(v)}</text>
        </g>
      ))}
      {xt.map((v) => (
        <g key={`x${v}`}>
          <line x1={sx(v)} x2={sx(v)} y1={m.top} y2={H - m.bottom} className="grid" />
          <text x={sx(v)} y={H - m.bottom + 16} textAnchor="middle" className="tick">{fmtTick(v)}</text>
        </g>
      ))}
      {props.series.map((s, i) =>
        s.lo && s.hi ? <path key={`b${i}`} d={band(s.lo, s.hi)} fill={s.color ?? 'var(--accent)'} opacity={0.15} stroke="none" /> : null,
      )}
      {props.series.map((s, i) => (
        <path
          key={`s${i}`}
          d={path(s.y)}
          fill="none"
          stroke={s.color ?? 'var(--accent)'}
          strokeWidth={s.width ?? 2}
          strokeDasharray={s.dashed ? '6 4' : undefined}
        />
      ))}
      {props.vlines?.map((v, i) =>
        inX(v.x) ? (
          <g key={`v${i}`}>
            <line x1={sx(v.x)} x2={sx(v.x)} y1={m.top} y2={H - m.bottom} stroke={v.color ?? 'var(--text-muted)'} strokeDasharray="3 3" />
            {v.label && (
              // to the left of the line when it is near the right edge (about 7 units per character at 11 px)
              <text
                x={sx(v.x) + (sx(v.x) + 4 + v.label.length * 7.5 > W - 2 ? -4 : 4)}
                y={m.top + 12}
                textAnchor={sx(v.x) + 4 + v.label.length * 7.5 > W - 2 ? 'end' : 'start'}
                className="tick"
                style={{ fill: v.color ?? 'var(--text-muted)' }}
              >
                {v.label}
              </text>
            )}
          </g>
        ) : null,
      )}
      {props.dots?.map((d, i) => (
        <g key={`d${i}`}>
          <circle cx={sx(d.x)} cy={sy(d.y)} r={4.5} fill={d.color ?? 'var(--accent)'} stroke="var(--bg)" strokeWidth={1.5} />
          {d.label && (
            <text x={sx(d.x) + 7} y={sy(d.y) - 7} className="tick" style={{ fill: d.color ?? 'var(--text)' }}>{d.label}</text>
          )}
        </g>
      ))}
      <line x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} className="axis" />
      <line x1={m.left} x2={m.left} y1={m.top} y2={H - m.bottom} className="axis" />
      {props.xLabel && <text x={(m.left + W - m.right) / 2} y={H - 6} textAnchor="middle" className="label">{props.xLabel}</text>}
      {props.yLabel && (
        <text transform={`translate(14,${(m.top + H - m.bottom) / 2}) rotate(-90)`} textAnchor="middle" className="label">{props.yLabel}</text>
      )}
    </svg>
  );
}

/** A legend row in the site's style (swatch colour via --sw). */
export function Legend(props: { items: { label: string; color: string }[] }) {
  return (
    <div className="demo-legend">
      {props.items.map((it) => (
        <span key={it.label} style={{ ['--sw' as string]: it.color }}>
          {it.label}
        </span>
      ))}
    </div>
  );
}
