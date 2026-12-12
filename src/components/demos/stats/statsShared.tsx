/**
 * Shared pieces of the statistics demos (fork W: multiple-comparisons, fdr-bonferroni,
 * cluster-permutation): ERP CORE condition differences as rows for massUnivariate.ts, a
 * channels × time raster, and a histogram of a permutation distribution.
 */
import { useEffect, useId, useMemo, useState } from 'react';
import { loadErpcoreAverages, type ErpcoreAverages } from '../../../lib/data/erpcore';
import { colormaps } from '../../../lib/dsp/colormaps';
import { linearScale, markerLayout, niceTicks } from '../ui';

export type StatsParadigm = 'n400' | 'p3';

export const PARADIGM_INFO: Record<StatsParadigm, { label: string; contrast: string; py: 'N400' | 'P3' }> = {
  n400: { label: 'N400', contrast: 'unrelated − related words', py: 'N400' },
  p3: { label: 'P3', contrast: 'rare − frequent', py: 'P3' },
};

const cache = new Map<StatsParadigm, Promise<ErpcoreAverages>>();
export function useErpcore(paradigm: StatsParadigm): ErpcoreAverages | null {
  // Kept with its paradigm: for one render after a switch the old data are still held, and pairing them
  // with the new paradigm would, e.g., ask its code for participants it does not have.
  const [loaded, setLoaded] = useState<{ paradigm: StatsParadigm; avg: ErpcoreAverages } | null>(null);
  useEffect(() => {
    let alive = true;
    if (!cache.has(paradigm)) cache.set(paradigm, loadErpcoreAverages(paradigm));
    cache.get(paradigm)!.then((a) => alive && setLoaded({ paradigm, avg: a }));
    return () => {
      alive = false;
    };
  }, [paradigm]);
  return loaded?.paradigm === paradigm ? loaded.avg : null;
}

/**
 * Condition 1 − condition 2 for the first nSubj participants (file order), as rows of length
 * nCh·nT (index c·nT + t), in µV.
 */
export function differenceRows(avg: ErpcoreAverages, nSubj: number): Float64Array[] {
  const nCh = avg.meta.channels.length;
  const nT = avg.times.length;
  const n = Math.min(nSubj, avg.data[0].length);
  return Array.from({ length: n }, (_, s) => {
    const row = new Float64Array(nCh * nT);
    for (let c = 0; c < nCh; c++) {
      const a = avg.data[0][s][c];
      const b = avg.data[1][s][c];
      for (let t = 0; t < nT; t++) row[c * nT + t] = a[t] - b[t];
    }
    return row;
  });
}

/** Channel display order, front (top) to back (bottom), left before right within a row. */
export function frontToBack(avg: ErpcoreAverages): number[] {
  const u = avg.meta.u as unknown as number[][];
  return u
    .map((p, i) => ({ i, y: p[1], x: p[0] }))
    .sort((a, b) => b.y - a.y || a.x - b.x)
    .map((d) => d.i);
}

export const CLUSTER_COLORS = ['var(--accent)', 'var(--c-pitfall)', 'var(--c-decide)', 'var(--c-choose)', 'var(--c-math)'];

/**
 * Channels × time raster. values: length nCh·nT (c·nT + t). mask (optional): points with mask 0
 * are faded. outline (optional): a label per point (−1 = none); cells with a label are outlined
 * in that label's colour.
 */
export function StatRaster(props: {
  values: ArrayLike<number>;
  nCh: number;
  times: ArrayLike<number>;
  channels: string[];
  order: number[];
  vmax: number;
  mask?: ArrayLike<number> | null;
  outline?: Int32Array | null;
  outlineColors?: string[];
  title?: string;
  colorbarLabel?: string;
  width?: number;
  height?: number;
  /** Vertical lines (s). */
  markers?: number[];
}) {
  const { values, nCh, times, channels, order, vmax, mask, outline, title } = props;
  const nT = times.length;
  const W = props.width ?? 640;
  const H = props.height ?? 330;
  const m = { top: title ? 24 : 8, right: 64, bottom: 38, left: 44 };
  const pw = W - m.left - m.right;
  const ph = H - m.top - m.bottom;
  const [href, setHref] = useState('');
  const [dark, setDark] = useState(false);
  useEffect(() => {
    const el = document.documentElement;
    const upd = () => setDark(el.dataset.theme === 'dark' || (!el.dataset.theme && matchMedia('(prefers-color-scheme: dark)').matches));
    upd();
    const mo = new MutationObserver(upd);
    mo.observe(el, {
      attributes: true,
      attributeFilter: ['data-theme', 'class'],
    });
    return () => mo.disconnect();
  }, []);
  useEffect(() => {
    const canvas = document.createElement('canvas');
    canvas.width = nT;
    canvas.height = nCh;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(nT, nCh);
    const map = colormaps.rdbu;
    const bg = dark ? [40, 42, 48] : [236, 237, 240];
    for (let r = 0; r < nCh; r++) {
      const c = order[r];
      for (let t = 0; t < nT; t++) {
        const i = c * nT + t;
        // rdbu runs blue (low) to red (high)
        const k = Math.max(0, Math.min(255, Math.round(((values[i] / vmax + 1) / 2) * 255)));
        let rgb = [map[k * 3], map[k * 3 + 1], map[k * 3 + 2]];
        if (mask && !mask[i]) rgb = rgb.map((v, j) => Math.round(bg[j] * 0.8 + v * 0.2));
        const o = (r * nT + t) * 4;
        img.data[o] = rgb[0];
        img.data[o + 1] = rgb[1];
        img.data[o + 2] = rgb[2];
        img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    setHref(canvas.toDataURL());
  }, [values, mask, nT, nCh, order, vmax, dark]);

  const t0 = times[0];
  const t1 = times[nT - 1];
  const sx = linearScale([t0, t1], [m.left, m.left + pw]);
  const cw = pw / nT;
  const rh = ph / nCh;
  // Outline: horizontal and vertical edges between a labelled cell and a differently labelled one.
  const paths = useMemo(() => {
    if (!outline) return [];
    const byLabel = new Map<number, string[]>();
    const lab = (r: number, t: number) => (r < 0 || r >= nCh || t < 0 || t >= nT ? -1 : outline[order[r] * nT + t]);
    for (let r = 0; r < nCh; r++)
      for (let t = 0; t < nT; t++) {
        const L = lab(r, t);
        if (L < 0) continue;
        const x0 = m.left + t * cw;
        const y0 = m.top + r * rh;
        const segs = byLabel.get(L) ?? [];
        if (lab(r - 1, t) !== L) segs.push(`M${x0.toFixed(1)},${y0.toFixed(1)}h${cw.toFixed(2)}`);
        if (lab(r + 1, t) !== L) segs.push(`M${x0.toFixed(1)},${(y0 + rh).toFixed(1)}h${cw.toFixed(2)}`);
        if (lab(r, t - 1) !== L) segs.push(`M${x0.toFixed(1)},${y0.toFixed(1)}v${rh.toFixed(2)}`);
        if (lab(r, t + 1) !== L) segs.push(`M${(x0 + cw).toFixed(1)},${y0.toFixed(1)}v${rh.toFixed(2)}`);
        byLabel.set(L, segs);
      }
    return [...byLabel.entries()].map(([L, segs]) => ({ L, d: segs.join('') }));
  }, [outline, order, nCh, nT, cw, rh, m.left, m.top]);

  const tTicks = niceTicks(t0 * 1000, t1 * 1000, 6).filter((v) => v >= t0 * 1000 - 1e-6 && v <= t1 * 1000 + 1e-6);
  const cb = linearScale([-vmax, vmax], [m.top + ph, m.top]);
  const cmap = colormaps.rdbu;
  const gid = `sr-${useId().replace(/[^a-zA-Z0-9]/g, '')}`;
  const step = nCh > 16 ? 2 : 1;
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title ?? 'Channels by time map'}>
      {title && (
        <text x={m.left} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>
          {title}
        </text>
      )}
      {href && <image href={href} x={m.left} y={m.top} width={pw} height={ph} preserveAspectRatio="none" style={{ imageRendering: 'pixelated' }} />}
      <rect x={m.left} y={m.top} width={pw} height={ph} fill="none" stroke="var(--border)" />
      {paths.map(({ L, d }) => (
        <path key={L} d={d} stroke={(props.outlineColors ?? CLUSTER_COLORS)[L % (props.outlineColors ?? CLUSTER_COLORS).length]} strokeWidth={1.6} fill="none" />
      ))}
      {(props.markers ?? [0]).map((t) => (
        <line key={t} x1={sx(t)} x2={sx(t)} y1={m.top} y2={m.top + ph} stroke="var(--text-muted)" strokeDasharray="3 3" strokeWidth={1} />
      ))}
      {order.map((c, r) =>
        r % step === 0 ? (
          <text key={c} x={m.left - 4} y={m.top + (r + 0.5) * rh + 3.5} className="tick" textAnchor="end" style={{ fontSize: 9 }}>
            {channels[c]}
          </text>
        ) : null,
      )}
      {tTicks.map((v) => (
        <g key={v}>
          <line x1={sx(v / 1000)} x2={sx(v / 1000)} y1={m.top + ph} y2={m.top + ph + 4} className="axis" />
          <text x={sx(v / 1000)} y={m.top + ph + 15} className="tick" textAnchor="middle">
            {v}
          </text>
        </g>
      ))}
      <text x={m.left + pw / 2} y={H - 4} className="label" textAnchor="middle">
        time (ms)
      </text>
      <defs>
        <linearGradient id={gid} x1="0" y1="1" x2="0" y2="0">
          {Array.from({ length: 11 }, (_, i) => {
            const k = Math.round((i / 10) * 255);
            return <stop key={i} offset={i / 10} stopColor={`rgb(${cmap[k * 3]},${cmap[k * 3 + 1]},${cmap[k * 3 + 2]})`} />;
          })}
        </linearGradient>
      </defs>
      <rect x={W - m.right + 12} y={m.top} width={10} height={ph} fill={`url(#${gid})`} stroke="var(--border)" />
      {niceTicks(-vmax, vmax, 4).map((v) => (
        <text key={v} x={W - m.right + 26} y={cb(v) + 3.5} className="tick">
          {v}
        </text>
      ))}
      {props.colorbarLabel && (
        <text x={W - 6} y={m.top + ph / 2} className="label" textAnchor="middle" transform={`rotate(-90 ${W - 6} ${m.top + ph / 2})`}>
          {props.colorbarLabel}
        </text>
      )}
    </svg>
  );
}

/** Histogram of a permutation distribution with vertical markers. */
export function NullHistogram(props: {
  values: ArrayLike<number>;
  markers?: { x: number; label?: string; color?: string }[];
  xLabel: string;
  title?: string;
  width?: number;
  height?: number;
  bins?: number;
  xMax?: number;
  xMin?: number;
  yLabel?: string;
}) {
  const W = props.width ?? 640;
  const H = props.height ?? 200;
  const m = { top: props.title ? 24 : 10, right: 14, bottom: 40, left: 46 };
  const pw = W - m.left - m.right;
  const ph = H - m.top - m.bottom;
  const vals = Array.from(props.values);
  const lo = props.xMin ?? 0;
  let hi = props.xMax ?? Math.max(1e-9, ...vals, ...(props.markers ?? []).map((d) => d.x));
  if (props.xMax === undefined) hi = lo + (hi - lo) * 1.05;
  const nb = props.bins ?? 40;
  const counts = new Array(nb).fill(0);
  for (const v of vals) counts[Math.min(nb - 1, Math.max(0, Math.floor(((v - lo) / (hi - lo)) * nb)))]++;
  const cmax = Math.max(1, ...counts);
  const sx = linearScale([lo, hi], [m.left, m.left + pw]);
  const sy = linearScale([0, cmax], [m.top + ph, m.top]);
  return (
    <svg className="demo-plot" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={props.title ?? 'Permutation distribution'}>
      {props.title && (
        <text x={m.left} y={15} className="label" style={{ fontWeight: 600, fill: 'var(--text)' }}>
          {props.title}
        </text>
      )}
      {counts.map((c, i) =>
        c ? (
          <rect key={i} x={sx(lo + (i * (hi - lo)) / nb) + 0.5} width={Math.max(0.5, pw / nb - 1)} y={sy(c)} height={m.top + ph - sy(c)} fill="var(--text-muted)" opacity={0.55} />
        ) : null,
      )}
      <line x1={m.left} x2={m.left + pw} y1={m.top + ph} y2={m.top + ph} className="axis" />
      {niceTicks(lo, hi, 6)
        .filter((v) => v >= lo && v <= hi)
        .map((v) => (
          <text key={v} x={sx(v)} y={m.top + ph + 15} className="tick" textAnchor="middle">
            {Math.abs(v) >= 1000 ? `${v / 1000}k` : v}
          </text>
        ))}
      {niceTicks(0, cmax, 3).map((v) => (
        <text key={v} x={m.left - 6} y={sy(v) + 3.5} className="tick" textAnchor="end">
          {v}
        </text>
      ))}
      <text x={m.left + pw / 2} y={H - 4} className="label" textAnchor="middle">
        {props.xLabel}
      </text>
      <text x={12} y={m.top + ph / 2} className="label" textAnchor="middle" transform={`rotate(-90 12 ${m.top + ph / 2})`}>
        {props.yLabel ?? 'permutations'}
      </text>
      {markerLayout(props.markers ?? [], (v) => Math.min(sx(v), m.left + pw - 1), m.left, m.left + pw).map(({ d, x, row, end }, i) => (
        <g key={i}>
          <line x1={x} x2={x} y1={m.top} y2={m.top + ph} stroke={d.color ?? 'var(--accent)'} strokeWidth={2} />
          {d.label && (
            <text x={end ? x - 4 : x + 4} y={m.top + 11 + row * 13} className="tick" textAnchor={end ? 'end' : 'start'} style={{ fill: d.color ?? 'var(--accent)' }}>
              {d.label}
            </text>
          )}
        </g>
      ))}
    </svg>
  );
}

/** p-value for display; with a permutation test the smallest possible value is 1/nPerm. */
export function fmtP(p: number): string {
  if (p >= 0.0095) return p.toFixed(2);
  if (p >= 0.001) return p.toFixed(3);
  return p.toExponential(1);
}

/** The value, updated only after it has stopped changing for `ms` (for heavy recomputations). */
export function useDebounced<T>(value: T, ms = 250): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setV(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return v;
}
