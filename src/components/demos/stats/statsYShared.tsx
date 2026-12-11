/**
 * Shared data loaders and plots of the mixed-models, Bayesian and effect-size demos (fork Y).
 */
import { useEffect, useState } from 'react';
import { linearScale, niceTicks } from '../ui';
import { n170ItemData, type N170Items, type N170ItemsJson } from './mmData';

const BASE = import.meta.env.BASE_URL.replace(/\/$/, '');

export interface StatsEffect {
  id: string;
  label: string;
  contrast: string;
  site: string;
  window: [number, number];
  source: 'authors' | 'averages';
  x1: number[];
  x2: number[];
}

let effectsP: Promise<StatsEffect[]> | null = null;
export function loadEffects(): Promise<StatsEffect[]> {
  if (!effectsP)
    effectsP = fetch(`${BASE}/data/stats_effects.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((j) => j.effects as StatsEffect[]);
  return effectsP;
}

let itemsP: Promise<N170Items> | null = null;
export function loadN170Items(): Promise<N170Items> {
  if (!itemsP)
    itemsP = fetch(`${BASE}/data/mm_n170_items.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((j: N170ItemsJson) => n170ItemData(j));
  return itemsP;
}

export function useLoaded<T>(load: () => Promise<T>): { data: T | null; error: string | null } {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    load().then(
      (d) => alive && setData(d),
      (e) => alive && setError(String(e)),
    );
    return () => {
      alive = false;
    };
  }, [load]);
  return { data, error };
}

export function diffOf(e: StatsEffect): number[] {
  return e.x1.map((v, i) => v - e.x2[i]);
}

/** Wilson 95% interval of a proportion. */
export function wilson(k: number, n: number): [number, number] {
  if (n === 0) return [0, 1];
  const z = 1.959964;
  const p = k / n;
  const den = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / den;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / den;
  return [Math.max(0, c - h), Math.min(1, c + h)];
}

/** Horizontal bars with optional intervals and a vertical reference line. */
export function HBars(props: {
  rows: { label: string; value: number; lo?: number; hi?: number; color?: string; note?: string }[];
  domain: [number, number];
  ref?: { x: number; label: string };
  xLabel: string;
  format?: (v: number) => string;
  label: string;
  labelWidth?: number;
}) {
  const { rows, domain, ref, xLabel, format = (v) => v.toFixed(2), label } = props;
  const W = 640;
  const L = props.labelWidth ?? 230;
  const R = 70;
  const rowH = 30;
  const top = 10;
  const H = top + rows.length * rowH + 40;
  const x = linearScale(domain, [L, W - R]);
  const ticks = niceTicks(domain[0], domain[1], 5);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
      {ticks.map((t) => (
        <g key={t}>
          <line className="grid" x1={x(t)} x2={x(t)} y1={top} y2={top + rows.length * rowH} />
          <text className="tick" x={x(t)} y={top + rows.length * rowH + 14} textAnchor="middle">
            {format(t)}
          </text>
        </g>
      ))}
      {rows.map((r, i) => {
        const y = top + i * rowH + rowH / 2;
        const col = r.color ?? 'var(--accent)';
        return (
          <g key={r.label}>
            <text className="tick" x={L - 8} y={y + 4} textAnchor="end" style={{ fontSize: 12, fill: 'var(--text)' }}>
              {r.label}
            </text>
            <rect x={x(Math.max(domain[0], 0))} y={y - 8} width={Math.max(0, x(Math.min(domain[1], r.value)) - x(Math.max(domain[0], 0)))} height={16} fill={col} opacity={0.75} rx={2} />
            {r.lo !== undefined && r.hi !== undefined && (
              <g stroke="var(--text)" strokeWidth={1.4}>
                <line x1={x(r.lo)} x2={x(Math.min(domain[1], r.hi))} y1={y} y2={y} />
                <line x1={x(r.lo)} x2={x(r.lo)} y1={y - 5} y2={y + 5} />
                <line x1={x(Math.min(domain[1], r.hi))} x2={x(Math.min(domain[1], r.hi))} y1={y - 5} y2={y + 5} />
              </g>
            )}
            <text className="tick" x={W - R + 6} y={y + 4} style={{ fill: 'var(--text)' }}>
              {r.note ?? format(r.value)}
            </text>
          </g>
        );
      })}
      {ref && (
        <g>
          <line x1={x(ref.x)} x2={x(ref.x)} y1={top - 4} y2={top + rows.length * rowH} stroke="var(--c-pitfall)" strokeDasharray="4 3" strokeWidth={1.5} />
          <text className="tick" x={x(ref.x) + 4} y={top + 6} style={{ fill: 'var(--c-pitfall)' }}>
            {ref.label}
          </text>
        </g>
      )}
      <text className="label" x={(L + W - R) / 2} y={H - 6} textAnchor="middle">
        {xLabel}
      </text>
    </svg>
  );
}

/** Format a Bayes factor: 3 significant digits, scientific beyond 1e5, fractions below 1 as 1/x too. */
export function fmtBf(bf: number): string {
  if (!Number.isFinite(bf)) return '–';
  if (bf >= 1e5) {
    const e = Math.floor(Math.log10(bf));
    return `${(bf / 10 ** e).toFixed(1)} × 10${sup(e)}`;
  }
  if (bf >= 1) return bf >= 100 ? bf.toFixed(0) : bf.toPrecision(3);
  if (bf > 1e-5) return `${bf.toPrecision(2)} (1/${(1 / bf).toPrecision(3)})`;
  return bf.toExponential(1);
}

function sup(e: number): string {
  const map: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
  return String(e)
    .split('')
    .map((c) => map[c] ?? c)
    .join('');
}

/** Jeffreys/Lee–Wagenmakers verbal category, for orientation only. */
export function bfLabel(bf10: number): string {
  const b = bf10 >= 1 ? bf10 : 1 / bf10;
  const dir = bf10 >= 1 ? 'for H₁' : 'for H₀';
  if (b < 3) return 'anecdotal';
  if (b < 10) return `moderate ${dir}`;
  if (b < 30) return `strong ${dir}`;
  if (b < 100) return `very strong ${dir}`;
  return `extreme ${dir}`;
}
