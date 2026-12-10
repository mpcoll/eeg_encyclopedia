/**
 * Helpers shared by the demos on the analysis/difference-waves page: Gaussian-shaped ERP
 * components, fixed noise for averages, window means and a small scatter plot.
 */
import { colouredNoise } from '../../../lib/dsp/simulate';
import { gaussian, rng } from '../../../lib/dsp/random';
import { linearScale, niceTicks } from '../ui';

/** A Gaussian-shaped component: amplitude (µV) at `center` (s), SD `width` (s). */
export function bump(times: ArrayLike<number>, amp: number, center: number, width: number): Float64Array {
  return Float64Array.from(times as ArrayLike<number>, (t) => amp * Math.exp(-0.5 * ((t - center) / width) ** 2));
}

/** A smooth ramp from 0 (before t0) to 1 (at t1 and after), then held. */
export function ramp(times: ArrayLike<number>, t0: number, t1: number): Float64Array {
  return Float64Array.from(times as ArrayLike<number>, (t) => {
    const x = (t - t0) / (t1 - t0);
    return x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x);
  });
}

/** `count` independent pink-noise vectors with unit SD, from a fixed seed (the noise of an average). */
export function fixedNoise(n: number, count: number, seed: number): Float64Array[] {
  const randn = gaussian(rng(seed));
  return Array.from({ length: count }, () => colouredNoise(n, 1, randn));
}

export function add(...xs: ArrayLike<number>[]): Float64Array {
  const out = new Float64Array(xs[0].length);
  for (const x of xs) for (let i = 0; i < out.length; i++) out[i] += x[i];
  return out;
}

export function sub(a: ArrayLike<number>, b: ArrayLike<number>): Float64Array {
  return Float64Array.from({ length: a.length }, (_, i) => a[i] - b[i]);
}

export function scale(a: ArrayLike<number>, k: number): Float64Array {
  return Float64Array.from({ length: a.length }, (_, i) => a[i] * k);
}

/** Mean of x over times within [t0, t1]. */
export function windowMean(times: ArrayLike<number>, x: ArrayLike<number>, t0: number, t1: number): number {
  let s = 0;
  let n = 0;
  for (let i = 0; i < times.length; i++) if (times[i] >= t0 - 1e-9 && times[i] <= t1 + 1e-9) (s += x[i]), n++;
  return s / n;
}

/** SD of x over times within [t0, t1]. */
export function windowSd(times: ArrayLike<number>, x: ArrayLike<number>, t0: number, t1: number): number {
  const m = windowMean(times, x, t0, t1);
  let s = 0;
  let n = 0;
  for (let i = 0; i < times.length; i++) if (times[i] >= t0 - 1e-9 && times[i] <= t1 + 1e-9) (s += (x[i] - m) ** 2), n++;
  return Math.sqrt(s / (n - 1));
}

/** Most negative (or positive) value of x within [t0, t1], with its time. */
export function extremum(times: ArrayLike<number>, x: ArrayLike<number>, t0: number, t1: number, sign: -1 | 1): { t: number; v: number } {
  let best = { t: NaN, v: sign * -Infinity };
  for (let i = 0; i < times.length; i++) {
    if (times[i] < t0 || times[i] > t1) continue;
    if (sign * x[i] > sign * best.v) best = { t: times[i], v: x[i] };
  }
  return best;
}

export function pearson(x: number[], y: number[]): number {
  const n = x.length;
  const mx = x.reduce((a, b) => a + b, 0) / n;
  const my = y.reduce((a, b) => a + b, 0) / n;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    sxy += (x[i] - mx) * (y[i] - my);
    sxx += (x[i] - mx) ** 2;
    syy += (y[i] - my) ** 2;
  }
  return sxy / Math.sqrt(sxx * syy);
}

/** A minimal scatter plot in the style of LinePlot. */
export function DWScatter(props: {
  x: number[];
  y: number[];
  xLabel: string;
  yLabel: string;
  xDomain: [number, number];
  yDomain: [number, number];
  title?: string;
  width?: number;
  height?: number;
  color?: string;
}) {
  const { x, y, xLabel, yLabel, xDomain, yDomain, title, width = 420, height = 240, color = 'var(--accent)' } = props;
  const m = { top: title ? 24 : 12, right: 14, bottom: 42, left: 56 };
  const sx = linearScale(xDomain, [m.left, width - m.right]);
  const sy = linearScale(yDomain, [height - m.bottom, m.top]);
  const clampY = (v: number) => Math.max(m.top, Math.min(height - m.bottom, sy(v)));
  return (
    <svg className="demo-plot" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={title ?? `${yLabel} vs ${xLabel}`}>
      {title && <text x={m.left} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{title}</text>}
      {niceTicks(yDomain[0], yDomain[1], 4).map((v) => (
        <g key={`y${v}`}>
          <line x1={m.left} x2={width - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">{v}</text>
        </g>
      ))}
      {niceTicks(xDomain[0], xDomain[1], 5).map((v) => (
        <text key={`x${v}`} x={sx(v)} y={height - m.bottom + 16} className="tick" textAnchor="middle">{v}</text>
      ))}
      <line x1={m.left} x2={width - m.right} y1={height - m.bottom} y2={height - m.bottom} className="axis" />
      {x.map((xi, i) => (
        <circle key={i} cx={sx(xi)} cy={clampY(y[i])} r={3.5} fill={color} fillOpacity={0.7} stroke="var(--bg-elev)" strokeWidth={1} />
      ))}
      <text x={(m.left + width - m.right) / 2} y={height - 6} className="label" textAnchor="middle">{xLabel}</text>
      <text transform={`translate(14 ${(m.top + height - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">{yLabel}</text>
    </svg>
  );
}
