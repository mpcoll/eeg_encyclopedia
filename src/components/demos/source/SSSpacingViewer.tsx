/**
 * Where the sources of each MNE spacing (oct4 … ico5) fall on fsaverage's left hemisphere.
 * Drawn with a small canvas painter (ico-5 surface, 20,480 triangles) rather than BrainView,
 * because ico5 has 10,242 points per hemisphere, more markers than one WebGL marker mesh holds.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { Segmented, fmt } from '../ui';
import CodeBlock from '../CodeBlock';
import {
  SPACING_NAMES,
  SPACING_TABLE,
  VIEW_PRESETS,
  loadSpacingData,
  paintOrder,
  rotatePoints,
  viewRotation,
  type SpacingData,
  type SpacingName,
} from '../../../lib/data/sourceSpacing';
import { spacingViewerCode } from './code/sourceSpace';

function useDark(): boolean {
  const [dark, setDark] = useState(false);
  useEffect(() => {
    const get = () => document.documentElement.dataset.theme === 'dark';
    setDark(get());
    const mo = new MutationObserver(() => setDark(get()));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => mo.disconnect();
  }, []);
  return dark;
}

export default function SSSpacingViewer() {
  const [data, setData] = useState<SpacingData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [spacing, setSpacing] = useState<SpacingName>('oct6');
  const [surface, setSurface] = useState<'white' | 'inflated'>('white');
  const [view, setView] = useState<[number, number]>(VIEW_PRESETS.Lateral);
  const [width, setWidth] = useState(0);
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{ x: number; y: number; az: number; el: number } | null>(null);
  const dark = useDark();

  useEffect(() => {
    let live = true;
    loadSpacingData().then((d) => live && setData(d), (e) => live && setError(`Could not load the source spaces (${e instanceof Error ? e.message : String(e)}).`));
    return () => {
      live = false;
    };
  }, []);
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  const set = data?.sets.find((s) => s.name === spacing) ?? null;

  useEffect(() => {
    const cv = canvas.current;
    if (!cv || !data || !set || width === 0) return;
    const raf = requestAnimationFrame(() => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const W = width;
      const H = Math.round(width * 0.68);
      cv.width = Math.round(W * dpr);
      cv.height = Math.round(H * dpr);
      cv.style.height = `${H}px`;
      const ctx = cv.getContext('2d');
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      const R = viewRotation(view[0], view[1]);
      const surf = surface === 'white' ? data.white : data.inflated;
      const pts = surface === 'white' ? set.white : set.inflated;
      const rv = rotatePoints(R, surf);
      const rp = rotatePoints(R, pts);
      // fit: the surface's projected extent
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (let i = 0; i < rv.length; i += 3) {
        x0 = Math.min(x0, rv[i]);
        x1 = Math.max(x1, rv[i]);
        y0 = Math.min(y0, rv[i + 1]);
        y1 = Math.max(y1, rv[i + 1]);
      }
      const s = 0.94 * Math.min(W / (x1 - x0), H / (y1 - y0));
      const cx = W / 2 - (s * (x0 + x1)) / 2;
      const cy = H / 2 + (s * (y0 + y1)) / 2;
      const { order, shade } = paintOrder(rv, data.tris, rp, surface === 'white' ? 0.9 : 0.6);
      const base = dark ? [0.42, 0.3] : [0.86, 0.66]; // gyral, sulcal grey
      const r = Math.max(1.1, Math.min(4.5, s * 0.14 * SPACING_TABLE[spacing].edgeMm));
      const ptFill = dark ? '#ffb347' : '#d9480f';
      const ptEdge = dark ? '#1b1b1b' : '#ffffff';
      const t = data.tris;
      for (let k = 0; k < order.length; k++) {
        const o = order[k];
        if (o >= 0) {
          const a = t[3 * o], b = t[3 * o + 1], c = t[3 * o + 2];
          const sul = (data.sulc[a] + data.sulc[b] + data.sulc[c]) / 3;
          const u = Math.max(0, Math.min(1, 0.5 + sul / 2.4));
          const g = base[0] + (base[1] - base[0]) * u;
          const lum = Math.round(255 * g * (0.62 + 0.38 * shade[o]));
          const col = `rgb(${lum},${lum},${Math.min(255, lum + 4)})`;
          ctx.fillStyle = col;
          ctx.strokeStyle = col;
          ctx.lineWidth = 0.6;
          ctx.beginPath();
          ctx.moveTo(cx + s * rv[3 * a], cy - s * rv[3 * a + 1]);
          ctx.lineTo(cx + s * rv[3 * b], cy - s * rv[3 * b + 1]);
          ctx.lineTo(cx + s * rv[3 * c], cy - s * rv[3 * c + 1]);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        } else {
          const i = -o - 1;
          ctx.beginPath();
          ctx.arc(cx + s * rp[3 * i], cy - s * rp[3 * i + 1], r, 0, 2 * Math.PI);
          ctx.fillStyle = ptFill;
          ctx.fill();
          if (r > 1.6) {
            ctx.lineWidth = 0.7;
            ctx.strokeStyle = ptEdge;
            ctx.stroke();
          }
        }
      }
    });
    return () => cancelAnimationFrame(raf);
  }, [data, set, surface, view, width, dark, spacing]);

  const presetName = useMemo(() => Object.entries(VIEW_PRESETS).find(([, v]) => v[0] === view[0] && v[1] === view[1])?.[0] ?? '', [view]);
  const row = SPACING_TABLE[spacing];

  const onDown = (e: React.PointerEvent) => {
    drag.current = { x: e.clientX, y: e.clientY, az: view[0], el: view[1] };
    (e.target as Element).setPointerCapture?.(e.pointerId);
  };
  const onMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const az = d.az - (e.clientX - d.x) * 0.5;
    const el = Math.max(-89.9, Math.min(89.9, d.el + (e.clientY - d.y) * 0.5));
    setView([az, el]);
  };
  const onUp = () => {
    drag.current = null;
  };

  return (
    <div>
      <div className="demo-controls" style={{ marginTop: 0 }}>
        <Segmented label="Spacing" options={SPACING_NAMES.map((n) => ({ value: n, label: n }))} value={spacing} onChange={setSpacing} />
      </div>
      <div className="demo-controls">
        <Segmented label="Surface" options={[{ value: 'white', label: 'White matter' }, { value: 'inflated', label: 'Inflated' }]} value={surface} onChange={setSurface} />
        <Segmented
          label="View"
          options={Object.keys(VIEW_PRESETS).map((k) => ({ value: k, label: k }))}
          value={presetName}
          onChange={(k) => setView(VIEW_PRESETS[k])}
        />
      </div>
      <div ref={wrap} style={{ marginTop: '0.8rem', position: 'relative' }}>
        {error ? (
          <p className="demo-note">{error}</p>
        ) : (
          <canvas
            ref={canvas}
            role="img"
            aria-label={`Left hemisphere of fsaverage with the ${set?.n ?? ''} sources of the ${spacing} source space drawn as dots`}
            style={{ width: '100%', display: 'block', touchAction: 'none', cursor: 'grab' }}
            onPointerDown={onDown}
            onPointerMove={onMove}
            onPointerUp={onUp}
            onPointerCancel={onUp}
          />
        )}
        {!data && !error && <p className="demo-note">Loading the source spaces…</p>}
      </div>
      <p className="demo-note">
        <strong>{spacing}</strong>: {set ? set.n.toLocaleString('en') : '…'} sources in this hemisphere, {row.total.toLocaleString('en')} in both; neighbours {fmt(row.edgeMm, 2)} mm apart on average; {fmt(row.areaMm2, 2)} mm² of white-matter surface per source. Drag to turn the brain.
      </p>
      <CodeBlock code={spacingViewerCode({ spacing })} />
    </div>
  );
}
