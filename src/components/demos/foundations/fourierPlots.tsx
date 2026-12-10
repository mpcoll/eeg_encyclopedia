/** Small plotting helpers for the Fourier page: stem plots and the complex plane. */
import { LinePlot, linearScale } from '../ui';

/** A stem plot drawn with LinePlot: one vertical line per point, from `base` to its value. */
export function Stems(props: {
  x: number[];
  y: number[];
  base: number;
  xDomain: [number, number];
  yDomain: [number, number];
  color?: string;
  xLabel?: string;
  yLabel?: string;
  height?: number;
  width?: number;
  title?: string;
  /** Extra continuous series drawn under the stems, on their own x grid. */
  under?: { x: number[]; y: number[]; color?: string };
  highlight?: { x: number; y: number; color?: string }[];
  vlines?: { x: number; label?: string; color?: string }[];
  /** Per-point colours for the dots at the top of the stems. */
  dotColors?: string[];
  /** Draw a dot even where the value equals the base (e.g. a phase of 0°). */
  dotsAtBase?: boolean;
}) {
  const { x, y, base, color = 'var(--accent)' } = props;
  // LinePlot shares one x array between series: interleave the stems and the optional curve.
  const xs: number[] = [];
  const ys: number[] = [];
  x.forEach((xi, i) => {
    xs.push(xi, xi, xi);
    ys.push(base, y[i], NaN);
  });
  // One series per stem colour (dotColors also colours the stems).
  const palette = [...new Set(x.map((_, i) => props.dotColors?.[i] ?? color))];
  const stemSeries = palette.map((c) => ({ y: ys.map((v, j) => ((props.dotColors?.[Math.floor(j / 3)] ?? color) === c ? v : NaN)), color: c }));
  const series: { y: number[]; color?: string }[] = [];
  let X = xs;
  if (props.under) {
    const u = props.under;
    X = [...u.x, ...xs];
    series.push({ y: [...u.y, ...xs.map(() => NaN)], color: u.color ?? 'var(--text-muted)' });
    for (const st of stemSeries) series.push({ y: [...u.x.map(() => NaN), ...st.y], color: st.color });
  } else series.push(...stemSeries);
  const dots = x.map((xi, i) => ({ x: xi, y: y[i], color: props.dotColors?.[i] ?? color })).filter((d) => Number.isFinite(d.y) && (props.dotsAtBase || d.y - base > 1e-6 * (props.yDomain[1] - props.yDomain[0])));
  return (
    <LinePlot
      x={X}
      series={series}
      xDomain={props.xDomain}
      yDomain={props.yDomain}
      xLabel={props.xLabel}
      yLabel={props.yLabel}
      height={props.height ?? 200}
      width={props.width ?? 400}
      title={props.title}
      dots={[...dots, ...(props.highlight ?? [])]}
      vlines={props.vlines}
    />
  );
}

/** The complex plane: a vector from the origin to (re, im), with the circle of its length. */
export function ComplexPlane(props: { re: number; im: number; lim: number; size?: number; label?: string; color?: string }) {
  const S = props.size ?? 260;
  const m = 30;
  const sc = linearScale([-props.lim, props.lim], [m, S - m]);
  const sy = linearScale([-props.lim, props.lim], [S - m, m]);
  const r = Math.hypot(props.re, props.im);
  const color = props.color ?? 'var(--c-pitfall)';
  const ticks = [-props.lim / 2, props.lim / 2];
  return (
    <svg className="demo-plot" viewBox={`0 0 ${S} ${S}`} role="img" aria-label="Fourier coefficient on the complex plane" style={{ maxWidth: S }}>
      <line x1={m} x2={S - m} y1={sy(0)} y2={sy(0)} className="axis" />
      <line x1={sc(0)} x2={sc(0)} y1={m} y2={S - m} className="axis" />
      {ticks.map((v) => (
        <g key={v}>
          <text x={sc(v)} y={sy(0) + 14} className="tick" textAnchor="middle">{+v.toFixed(2)}</text>
          <text x={sc(0) - 5} y={sy(v) + 4} className="tick" textAnchor="end">{+v.toFixed(2)}</text>
        </g>
      ))}
      <circle cx={sc(0)} cy={sy(0)} r={Math.abs(sc(r) - sc(0))} fill="none" stroke="var(--text-muted)" strokeDasharray="3 3" />
      <line x1={sc(0)} y1={sy(0)} x2={sc(props.re)} y2={sy(props.im)} stroke={color} strokeWidth={2.2} />
      <circle cx={sc(props.re)} cy={sy(props.im)} r={4.5} fill={color} stroke="var(--bg-elev)" strokeWidth={1.5} />
      <text x={S - m} y={sy(0) - 6} className="label" textAnchor="end">real</text>
      <text x={sc(0) + 6} y={m - 8} className="label">imaginary</text>
      {props.label && <text x={m - 22} y={S - 8} className="tick">{props.label}</text>}
    </svg>
  );
}
