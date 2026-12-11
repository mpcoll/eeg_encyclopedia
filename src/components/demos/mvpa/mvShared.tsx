/**
 * Shared plots for the decoding and temporal-generalization pages: a decoding time-course plot
 * (thin per-participant lines, a band, significance bars) and a train × test generalization matrix.
 */
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { colormaps } from '../../../lib/dsp/colormaps';
import { linearScale, niceTicks } from '../ui';

export interface Curve {
  y: ArrayLike<number>;
  color?: string;
  width?: number;
  opacity?: number;
  dashed?: boolean;
}

export function CurvePlot(props: {
  x: number[];
  curves: Curve[];
  /** Shaded band (e.g. mean ± SEM or a permutation null). */
  bands?: { lo: ArrayLike<number>; hi: ArrayLike<number>; color?: string; opacity?: number }[];
  /** Horizontal reference lines (chance, a threshold). */
  hlines?: { y: number; label?: string; color?: string; dashed?: boolean }[];
  /** Significance bars drawn under the curves: one row per entry. */
  sig?: { mask: ArrayLike<boolean>; color?: string; label?: string }[];
  yDomain: [number, number];
  xLabel?: string;
  yLabel?: string;
  title?: string;
  height?: number;
  width?: number;
  vlines?: { x: number; label?: string }[];
}) {
  const { x, curves, bands, hlines, sig, yDomain, xLabel, yLabel, title, vlines } = props;
  const W = props.width ?? 640;
  const H = props.height ?? 260;
  const nSig = sig?.length ?? 0;
  const m = { top: title ? 24 : 12, right: 14, bottom: (xLabel ? 42 : 26) + nSig * 7, left: yLabel ? 56 : 40 };
  const sx = linearScale([x[0], x[x.length - 1]], [m.left, W - m.right]);
  const syRaw = linearScale(yDomain, [H - m.bottom, m.top]);
  const sy = (v: number) => Math.max(m.top - 2, Math.min(H - m.bottom + 2, syRaw(v)));
  const path = (ys: ArrayLike<number>) => {
    let d = '';
    let pen = false;
    for (let i = 0; i < x.length; i++) {
      const v = ys[i];
      if (!Number.isFinite(v)) {
        pen = false;
        continue;
      }
      d += `${pen ? 'L' : 'M'}${sx(x[i]).toFixed(1)},${sy(v).toFixed(1)}`;
      pen = true;
    }
    return d;
  };
  const area = (lo: ArrayLike<number>, hi: ArrayLike<number>) => {
    let d = '';
    for (let i = 0; i < x.length; i++) d += `${i ? 'L' : 'M'}${sx(x[i]).toFixed(1)},${sy(hi[i]).toFixed(1)}`;
    for (let i = x.length - 1; i >= 0; i--) d += `L${sx(x[i]).toFixed(1)},${sy(lo[i]).toFixed(1)}`;
    return d + 'Z';
  };
  const dx = x.length > 1 ? (sx(x[1]) - sx(x[0])) / 2 : 2;
  const xt = niceTicks(x[0], x[x.length - 1], 7);
  const yt = niceTicks(yDomain[0], yDomain[1], 5);
  const axisY = H - m.bottom + nSig * 7;
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? `${yLabel ?? 'score'} over time`}>
      {title && <text x={m.left} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{title}</text>}
      {yt.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.left} x2={W - m.right} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={m.left - 6} y={sy(v) + 4} className="tick" textAnchor="end">{v}</text>
        </g>
      ))}
      {bands?.map((b, i) => <path key={`b${i}`} d={area(b.lo, b.hi)} fill={b.color ?? 'var(--accent)'} opacity={b.opacity ?? 0.18} stroke="none" />)}
      {hlines?.map((h, i) => (
        <g key={`h${i}`}>
          <line x1={m.left} x2={W - m.right} y1={sy(h.y)} y2={sy(h.y)} stroke={h.color ?? 'var(--text-muted)'} strokeDasharray={h.dashed === false ? undefined : '4 3'} />
          {h.label && <text x={W - m.right - 4} y={sy(h.y) - 4} className="tick" textAnchor="end">{h.label}</text>}
        </g>
      ))}
      {vlines?.map((v, i) => (
        <g key={`v${i}`}>
          <line x1={sx(v.x)} x2={sx(v.x)} y1={m.top} y2={H - m.bottom} stroke="var(--text-muted)" strokeDasharray="3 3" />
          {v.label && <text x={sx(v.x) + 4} y={m.top + 10} className="tick">{v.label}</text>}
        </g>
      ))}
      {curves.map((c, i) => (
        <path key={i} d={path(c.y)} fill="none" stroke={c.color ?? 'var(--accent)'} strokeWidth={c.width ?? 1.8} opacity={c.opacity ?? 1} strokeDasharray={c.dashed ? '5 4' : undefined} />
      ))}
      {sig?.map((s, r) => {
        const yy = H - m.bottom + 3 + r * 7;
        return (
          <g key={`s${r}`}>
            {Array.from({ length: x.length }, (_, i) =>
              s.mask[i] ? <rect key={i} x={sx(x[i]) - dx} y={yy} width={2 * dx} height={4} fill={s.color ?? 'var(--c-pitfall)'} /> : null,
            )}
          </g>
        );
      })}
      <line x1={m.left} x2={W - m.right} y1={axisY} y2={axisY} className="axis" />
      {xt.map((v) => (
        <text key={`x${v}`} x={sx(v)} y={axisY + 16} className="tick" textAnchor="middle">{v}</text>
      ))}
      {xLabel && <text x={(m.left + W - m.right) / 2} y={H - 6} className="label" textAnchor="middle">{xLabel}</text>}
      {yLabel && (
        <text transform={`translate(14 ${(m.top + H - m.bottom) / 2}) rotate(-90)`} className="label" textAnchor="middle">{yLabel}</text>
      )}
    </svg>
  );
}

/** Small colour legend for CurvePlot. */
export function Legend(props: { items: { label: string; color: string; dashed?: boolean; band?: boolean }[] }) {
  return (
    <div className="demo-readout" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem 1rem', marginTop: 0 }}>
      {props.items.map((it) => (
        <span key={it.label} style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
          <svg width="22" height="10" aria-hidden="true">
            {it.band ? (
              <rect x="0" y="1" width="22" height="8" fill={it.color} opacity={0.25} />
            ) : (
              <line x1="0" x2="22" y1="5" y2="5" stroke={it.color} strokeWidth="2.2" strokeDasharray={it.dashed ? '4 3' : undefined} />
            )}
          </svg>
          {it.label}
        </span>
      ))}
    </div>
  );
}

/**
 * Train-time × test-time matrix of scores (train on the vertical axis, test on the horizontal,
 * as MNE plots it), diverging colours centred on chance, optional outline of a mask (significant
 * cluster) and a highlighted training row.
 */
export function TGMatrix(props: {
  matrix: ArrayLike<number>;
  timesMs: number[];
  /** Colour range: chance ± spread. */
  chance?: number;
  spread: number;
  mask?: ArrayLike<boolean>;
  trainIdx?: number;
  title?: string;
  unit?: string;
  size?: number;
  onPick?: (trainIdx: number) => void;
}) {
  const { matrix, timesMs, mask, trainIdx, title, onPick } = props;
  const chance = props.chance ?? 0.5;
  const spread = props.spread;
  const T = timesMs.length;
  const [href, setHref] = useState('');
  useEffect(() => {
    const canvas = document.createElement('canvas');
    canvas.width = T;
    canvas.height = T;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(T, T);
    const cm = colormaps.rdbu;
    for (let r = 0; r < T; r++)
      for (let c = 0; c < T; c++) {
        // image row 0 = top = last training time
        const v = matrix[(T - 1 - r) * T + c];
        const k = Math.max(0, Math.min(255, Math.round(((v - chance + spread) / (2 * spread)) * 255)));
        const o = (r * T + c) * 4;
        img.data[o] = cm[k * 3];
        img.data[o + 1] = cm[k * 3 + 1];
        img.data[o + 2] = cm[k * 3 + 2];
        img.data[o + 3] = 255;
      }
    ctx.putImageData(img, 0, 0);
    setHref(canvas.toDataURL());
  }, [matrix, T, chance, spread]);

  const S = props.size ?? 260;
  const m = { top: title ? 26 : 10, left: 54, right: 70, bottom: 44 };
  const W = m.left + S + m.right;
  const H = m.top + S + m.bottom;
  const cell = S / T;
  const t0 = timesMs[0] - (timesMs[1] - timesMs[0]) / 2;
  const t1 = timesMs[T - 1] + (timesMs[1] - timesMs[0]) / 2;
  const sx = linearScale([t0, t1], [m.left, m.left + S]);
  const sy = linearScale([t0, t1], [m.top + S, m.top]);
  const ticks = niceTicks(timesMs[0], timesMs[T - 1], 5).filter((v) => v >= t0 && v <= t1);

  const outline = useMemo(() => {
    if (!mask) return '';
    let d = '';
    const on = (a: number, b: number) => a >= 0 && b >= 0 && a < T && b < T && !!mask[a * T + b];
    for (let a = 0; a < T; a++)
      for (let b = 0; b < T; b++) {
        if (!on(a, b)) continue;
        const x0 = m.left + b * cell;
        const yTop = m.top + (T - 1 - a) * cell;
        if (!on(a + 1, b)) d += `M${x0.toFixed(1)},${yTop.toFixed(1)}h${cell.toFixed(2)}`;
        if (!on(a - 1, b)) d += `M${x0.toFixed(1)},${(yTop + cell).toFixed(1)}h${cell.toFixed(2)}`;
        if (!on(a, b - 1)) d += `M${x0.toFixed(1)},${yTop.toFixed(1)}v${cell.toFixed(2)}`;
        if (!on(a, b + 1)) d += `M${(x0 + cell).toFixed(1)},${yTop.toFixed(1)}v${cell.toFixed(2)}`;
      }
    return d;
  }, [mask, T, cell, m.left, m.top]);

  const gradId = useMemo(() => `tg-${Math.random().toString(36).slice(2)}`, []);
  const cm = colormaps.rdbu;
  const stops = Array.from({ length: 11 }, (_, i) => {
    const k = Math.round((i / 10) * 255);
    return { off: i / 10, c: `rgb(${cm[k * 3]},${cm[k * 3 + 1]},${cm[k * 3 + 2]})` };
  });
  const cbX = m.left + S + 18;
  const cbTicks = niceTicks(chance - spread, chance + spread, 5);
  const pick = (e: React.MouseEvent<SVGRectElement>) => {
    if (!onPick) return;
    const svg = e.currentTarget.ownerSVGElement!;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM()!.inverse());
    const a = T - 1 - Math.floor((p.y - m.top) / cell);
    if (a >= 0 && a < T) onPick(a);
  };
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? 'Temporal generalization matrix'} style={{ maxWidth: `${W * 1.25}px` }}>
      {title && <text x={m.left} y={16} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>{title}</text>}
      {href && <image href={href} x={m.left} y={m.top} width={S} height={S} preserveAspectRatio="none" style={{ imageRendering: 'pixelated' }} />}
      <rect x={m.left} y={m.top} width={S} height={S} fill="none" stroke="var(--border)" />
      <line x1={sx(t0)} y1={sy(t0)} x2={sx(t1)} y2={sy(t1)} stroke="var(--text)" strokeOpacity={0.45} strokeDasharray="3 3" />
      {sx(0) > m.left && <line x1={sx(0)} x2={sx(0)} y1={m.top} y2={m.top + S} stroke="var(--text)" strokeOpacity={0.3} />}
      {sy(0) < m.top + S && <line x1={m.left} x2={m.left + S} y1={sy(0)} y2={sy(0)} stroke="var(--text)" strokeOpacity={0.3} />}
      {outline && <path d={outline} fill="none" stroke="var(--text)" strokeWidth={1.6} />}
      {trainIdx !== undefined && (
        <rect x={m.left} y={m.top + (T - 1 - trainIdx) * cell} width={S} height={cell} fill="none" stroke="var(--c-decide)" strokeWidth={2} />
      )}
      {onPick && <rect x={m.left} y={m.top} width={S} height={S} fill="transparent" style={{ cursor: 'pointer' }} onClick={pick} />}
      {ticks.map((v) => (
        <g key={v}>
          <text x={sx(v)} y={m.top + S + 15} className="tick" textAnchor="middle">{v}</text>
          <text x={m.left - 5} y={sy(v) + 4} className="tick" textAnchor="end">{v}</text>
        </g>
      ))}
      <text x={m.left + S / 2} y={H - 8} className="label" textAnchor="middle">Testing time (ms)</text>
      <text transform={`translate(13 ${m.top + S / 2}) rotate(-90)`} className="label" textAnchor="middle">Training time (ms)</text>
      <defs>
        <linearGradient id={gradId} x1="0" y1="1" x2="0" y2="0">
          {stops.map((s) => <stop key={s.off} offset={s.off} stopColor={s.c} />)}
        </linearGradient>
      </defs>
      <rect x={cbX} y={m.top} width={11} height={S} fill={`url(#${gradId})`} stroke="var(--border)" />
      {cbTicks.map((v) => (
        <text key={v} x={cbX + 15} y={m.top + S * (1 - (v - chance + spread) / (2 * spread)) + 4} className="tick">{v}</text>
      ))}
      <text x={cbX + 5} y={m.top - 4} className="tick" textAnchor="middle">{props.unit ?? 'AUC'}</text>
    </svg>
  );
}

/** Two demo panels side by side on wide screens, stacked on narrow ones. */
export function Pair(props: { children: ReactNode }) {
  return <div className="demo-pair">{props.children}</div>;
}

/** Run `step(i)` for i = 0..n-1 in small slices so the page stays responsive; returns progress. */
export function useChunkedRun(n: number, step: (i: number) => void, deps: unknown[], active: boolean): number {
  const [done, setDone] = useState(0);
  useEffect(() => {
    setDone(0);
    if (!active) return;
    let i = 0;
    let cancelled = false;
    const tick = () => {
      if (cancelled) return;
      const t0 = performance.now();
      while (i < n && performance.now() - t0 < 40) step(i++);
      setDone(i);
      if (i < n) setTimeout(tick, 0);
    };
    const id = setTimeout(tick, 0);
    return () => {
      cancelled = true;
      clearTimeout(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, active, n]);
  return done;
}

/** Segmented control that wraps on narrow screens. */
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
