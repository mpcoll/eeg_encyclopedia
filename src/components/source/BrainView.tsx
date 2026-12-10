/**
 * 3D views of the fsaverage cortex (and optionally the scalp and electrodes) for the Source
 * localization pages. Dependency-free WebGL (see glScene.ts).
 *
 *   <BrainView mesh={mesh} values={estimate} threshold={0.3 * max} views={['lateral-left', 'ventral']} />
 *   <HeadView mesh={mesh} montage={names} />
 *
 * - values: one number per ico-4 vertex (5124) or per ico-3 source (1284, upsampled).
 * - The WebGL context is created only while the view is on screen (or near it) and released when it
 *   scrolls away, so many views can live on one page (browsers allow ~16 contexts at once).
 * - Drag to rotate (the viewport under the pointer); click to pick a vertex (onPick).
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { colormaps } from '../../lib/dsp/colormaps';
import { ico3ToIco4, electrodeIndices, type SourceMesh } from '../../lib/data/sourceModel';
import { GLScene, MeshBuilder, cssColor, pickVertex, rotateView, toView, vertexNormals, viewMatrix, type Mat3, type MeshData, type ViewName, type Viewport } from './glScene';

export type { ViewName } from './glScene';

export interface BrainMarker {
  /** ico-4 vertex (placed on the displayed surface) … */
  vertex?: number;
  /** … or a position in metres (MRI coordinates; meaningful on the pial/white surface only). */
  pos?: [number, number, number];
  /** CSS colour, e.g. 'var(--fig-accent)' (default) or '#000'. */
  color?: string;
  label?: string;
  /** 'point' (sphere, default) or 'arrow' (needs dir: a dipole moment direction). */
  kind?: 'point' | 'arrow';
  dir?: [number, number, number];
  /** Sphere radius or arrow length in metres (default 3.5 mm / 22 mm). */
  size?: number;
  /** Show faintly when hidden behind the cortex (default true). */
  ghost?: boolean;
}

export interface BrainHighlight {
  vertices: ArrayLike<number>;
  color?: string;
  /** 'fill' paints the vertices, 'outline' only those on the boundary (default). */
  mode?: 'fill' | 'outline';
}

export interface ElectrodeSpec {
  names: string[];
  /** One colour for all or one per electrode (CSS). Default var(--fig-ink). */
  colors?: string | string[];
  /** Show name labels: true for all, or the names to label. */
  labels?: boolean | string[];
  /** Sphere radius in metres (default 4 mm). */
  size?: number;
}

export interface BrainViewProps {
  mesh: SourceMesh | null;
  values?: ArrayLike<number> | null;
  /** 'diverging' (blue-white-red, symmetric limits; default) or 'sequential' (viridis, from 0). */
  colormap?: 'diverging' | 'sequential';
  /** Colour limits; default ±max|v| (diverging) or [0, max v] (sequential). */
  limits?: [number, number];
  /** Values with |v| below this (diverging) or v below this (sequential) show as plain cortex. */
  threshold?: number;
  surface?: 'pial' | 'white' | 'inflated';
  views?: ViewName[];
  /** Viewports per row (default: all in one row). On narrow screens (≤ 560 px) a single column of
   * several views are laid out two per row, unless narrowColumns says otherwise. */
  columns?: number;
  /** Viewports per row on narrow screens (≤ 560 px); default 2 (or 1 for a single view). */
  narrowColumns?: number;
  /** Width / height of each viewport (default 1.3). */
  viewAspect?: number;
  /** Show a small name under each viewport (default true when several views). */
  viewLabels?: boolean;
  rotatable?: boolean;
  markers?: BrainMarker[];
  highlights?: BrainHighlight[];
  /** Paint the Desikan–Killiany atlas colours on the cortex (values are ignored). */
  atlas?: boolean;
  onPick?: (vertex: number) => void;
  /** Colour bar under the views; give a unit/label, or false to hide. Default shown when values. */
  colorbar?: false | { unit?: string; label?: string; format?: (v: number) => string };
  /** HeadView options. */
  showBrain?: boolean;
  showScalp?: boolean;
  scalpAlpha?: number;
  electrodes?: ElectrodeSpec;
  /** Accessible description of what the view shows. */
  ariaLabel?: string;
  /** Max CSS width of the whole figure (default none). */
  maxWidth?: number;
}

const VIEW_NAMES: Record<ViewName, string> = {
  'lateral-left': 'Left lateral',
  'lateral-right': 'Right lateral',
  'medial-left': 'Left medial',
  'medial-right': 'Right medial',
  dorsal: 'Top',
  ventral: 'Bottom',
  anterior: 'Front',
  posterior: 'Back',
};

function isDark() {
  return typeof document !== 'undefined' && document.documentElement.dataset.theme === 'dark';
}

function useTheme(): boolean {
  const [dark, setDark] = useState(false);
  useEffect(() => {
    setDark(isDark());
    const mo = new MutationObserver(() => setDark(isDark()));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => mo.disconnect();
  }, []);
  return dark;
}

function lutColor(map: Uint8ClampedArray, t: number): [number, number, number] {
  const i = Math.max(0, Math.min(255, Math.round(t * 255)));
  return [map[i * 3] / 255, map[i * 3 + 1] / 255, map[i * 3 + 2] / 255];
}

/** Default colour limits for values. */
export function autoLimits(values: ArrayLike<number>, colormap: 'diverging' | 'sequential'): [number, number] {
  let mx = 0;
  let mn = Infinity;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) continue;
    mx = Math.max(mx, colormap === 'diverging' ? Math.abs(v) : v);
    mn = Math.min(mn, v);
  }
  if (colormap === 'diverging') return [-(mx || 1), mx || 1];
  return [Math.min(0, mn), mx || 1];
}

export default function BrainView(props: BrainViewProps) {
  const {
    mesh,
    colormap = 'diverging',
    surface = 'pial',
    views = ['lateral-left'],
    viewAspect = 1.3,
    rotatable = true,
    showBrain = true,
    showScalp = false,
    scalpAlpha = 0.22,
  } = props;
  const narrow = useNarrow();
  const wide = Math.min(props.columns ?? views.length, views.length);
  const columns = narrow ? Math.min(views.length, props.narrowColumns ?? 2) : wide;
  const rows = Math.ceil(views.length / columns);
  const dark = useTheme();
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const sceneRef = useRef<GLScene | null>(null);
  const [canvasKey, setCanvasKey] = useState(0);
  const [sceneId, setSceneId] = useState(0);
  const [width, setWidth] = useState(0);
  const [visible, setVisible] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const rotRef = useRef<Mat3[]>(views.map((v) => viewMatrix(v)));
  const frame = useRef(0);
  const viewsKey = views.join(',');

  useEffect(() => {
    rotRef.current = views.map((v) => viewMatrix(v));
    requestDraw();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [viewsKey]);

  // Size
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(Math.floor(el.clientWidth)));
    ro.observe(el);
    setWidth(Math.floor(el.clientWidth));
    return () => ro.disconnect();
  }, []);

  // Visibility → create / release the WebGL context
  useEffect(() => {
    const el = wrapRef.current;
    if (!el || typeof IntersectionObserver === 'undefined') {
      setVisible(true);
      return;
    }
    let timer: ReturnType<typeof setTimeout> | null = null;
    const io = new IntersectionObserver(
      (entries) => {
        const on = entries.some((e) => e.isIntersecting);
        if (on) {
          if (timer) clearTimeout(timer);
          timer = null;
          setVisible(true);
        } else if (!timer) timer = setTimeout(() => setVisible(false), 1500);
      },
      { rootMargin: '400px 0px' },
    );
    io.observe(el);
    return () => {
      io.disconnect();
      if (timer) clearTimeout(timer);
    };
  }, []);

  const height = width > 0 ? Math.round(((width / columns) / viewAspect) * rows) : 0;

  // Geometry of the cortex for the chosen surface
  const brainGeom = useMemo(() => {
    if (!mesh) return null;
    const P = surface === 'pial' ? mesh.pial : surface === 'inflated' ? mesh.inflated : mesh.pos;
    const nrm = vertexNormals(P, mesh.tris, mesh.nVertices);
    return { pos: P, nrm, idx: Uint16Array.from(mesh.tris) };
  }, [mesh, surface]);

  // Vertex colours of the cortex
  const values = useMemo(() => {
    if (!mesh || !props.values) return null;
    if (props.values.length === mesh.nVertices) return props.values;
    if (props.values.length === mesh.ico3.length) return ico3ToIco4(mesh, props.values);
    throw new Error(`BrainView: values must have ${mesh.nVertices} or ${mesh.ico3.length} entries`);
  }, [mesh, props.values]);
  const limits = useMemo<[number, number]>(() => props.limits ?? (values ? autoLimits(values, colormap) : [-1, 1]), [props.limits, values, colormap]);

  const brainColors = useMemo(() => {
    if (!mesh) return null;
    const n = mesh.nVertices;
    const col = new Float32Array(n * 3);
    const gy = dark ? 0.6 : 0.8;
    const su = dark ? 0.4 : 0.58;
    const map = colormap === 'diverging' ? colormaps.rdbu : colormaps.viridis;
    const thr = props.threshold ?? -Infinity;
    const [lo, hi] = limits;
    const atlasRgb = props.atlas ? mesh.labelColors.map((c) => cssColor(c)) : null;
    for (let v = 0; v < n; v++) {
      const s = mesh.sulc[v];
      const g = su + (gy - su) * (0.5 - 0.5 * Math.tanh(s / 0.6));
      let rgb: [number, number, number] = [g, g, g];
      if (atlasRgb) {
        const l = mesh.label[v];
        if (l >= 0) rgb = atlasRgb[l].map((x) => x * (0.75 + 0.25 * (g / gy))) as [number, number, number];
      } else if (values) {
        const x = values[v];
        const show = Number.isFinite(x) && (colormap === 'diverging' ? Math.abs(x) >= thr : x >= thr);
        if (show) rgb = lutColor(map, (x - lo) / (hi - lo || 1));
      }
      col[3 * v] = rgb[0];
      col[3 * v + 1] = rgb[1];
      col[3 * v + 2] = rgb[2];
    }
    if (props.highlights) {
      const nb = props.highlights.some((h) => (h.mode ?? 'outline') === 'outline') ? neighbours(mesh) : null;
      for (const h of props.highlights) {
        const rgb = cssColor(h.color ?? 'var(--fig-ink)', wrapRef.current ?? undefined);
        const set = new Uint8Array(n);
        for (let i = 0; i < h.vertices.length; i++) set[h.vertices[i]] = 1;
        for (let v = 0; v < n; v++) {
          if (!set[v]) continue;
          if ((h.mode ?? 'outline') === 'outline' && nb && nb[v].every((u) => set[u])) continue;
          col[3 * v] = rgb[0];
          col[3 * v + 1] = rgb[1];
          col[3 * v + 2] = rgb[2];
        }
      }
    }
    return col;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mesh, values, limits, colormap, props.threshold, props.atlas, props.highlights, dark]);

  // Marker & electrode geometry
  const markerGeom = useMemo<MeshData | null>(() => {
    if (!mesh || !props.markers?.length || !brainGeom) return null;
    const b = new MeshBuilder();
    for (const m of props.markers) {
      const p = m.vertex !== undefined ? [brainGeom.pos[3 * m.vertex], brainGeom.pos[3 * m.vertex + 1], brainGeom.pos[3 * m.vertex + 2]] : m.pos;
      if (!p) continue;
      const rgb = cssColor(m.color ?? 'var(--fig-accent)', wrapRef.current ?? undefined);
      if (m.kind === 'arrow' && m.dir) b.arrow(p, m.dir, m.size ?? 0.022, 0.0016, rgb);
      else b.sphere(p, m.size ?? 0.0035, rgb);
    }
    return b.build();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mesh, props.markers, brainGeom, dark]);

  const elecIdx = useMemo(() => (mesh && props.electrodes ? electrodeIndices(mesh, props.electrodes.names) : null), [mesh, props.electrodes]);
  const elecGeom = useMemo<MeshData | null>(() => {
    if (!mesh || !props.electrodes || !elecIdx) return null;
    const b = new MeshBuilder();
    const cols = props.electrodes.colors;
    elecIdx.forEach((e, k) => {
      const c = Array.isArray(cols) ? cols[k] : cols ?? 'var(--fig-ink)';
      b.sphere([mesh.electrodes.pos[3 * e], mesh.electrodes.pos[3 * e + 1], mesh.electrodes.pos[3 * e + 2]], props.electrodes!.size ?? 0.004, cssColor(c, wrapRef.current ?? undefined));
    });
    return b.build();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mesh, props.electrodes, elecIdx, dark]);

  const scalpGeom = useMemo<MeshData | null>(() => {
    if (!mesh || !showScalp) return null;
    const nV = mesh.scalpPos.length / 3;
    const rgb = cssColor('var(--fig-scalp)', wrapRef.current ?? undefined);
    const col = new Float32Array(nV * 3);
    for (let v = 0; v < nV; v++) col.set(rgb, 3 * v);
    return { pos: mesh.scalpPos, nrm: vertexNormals(mesh.scalpPos, mesh.scalpTris, nV), col, idx: Uint16Array.from(mesh.scalpTris) };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mesh, showScalp, dark]);

  // Per-viewport framing (centre of the displayed geometry; extent fitted to the rotation)
  const viewInfo = useMemo(() => {
    if (!mesh || !brainGeom) return null;
    return views.map((v) => {
      const hemi = v === 'medial-left' ? 0 : v === 'medial-right' ? 1 : -1;
      const range: [number, number] = hemi === 0 ? [0, mesh.nTrisLh * 3] : hemi === 1 ? [mesh.nTrisLh * 3, mesh.tris.length - mesh.nTrisLh * 3] : [0, mesh.tris.length];
      const pts = showScalp ? mesh.scalpPos : brainGeom.pos;
      const lo = [Infinity, Infinity, Infinity];
      const hi = [-Infinity, -Infinity, -Infinity];
      const n = pts.length / 3;
      for (let i = 0; i < n; i++) {
        if (!showScalp && hemi >= 0 && mesh.hemi[i] !== hemi) continue;
        for (let k = 0; k < 3; k++) {
          lo[k] = Math.min(lo[k], pts[3 * i + k]);
          hi[k] = Math.max(hi[k], pts[3 * i + k]);
        }
      }
      const center: [number, number, number] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
      return { hemi, range, center, pts };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mesh, brainGeom, viewsKey, showScalp]);

  const fit = useCallback(
    (k: number, R: Mat3): [number, number] => {
      const info = viewInfo![k];
      let mx = 0;
      let my = 0;
      const n = info.pts.length / 3;
      for (let i = 0; i < n; i += 2) {
        if (!showScalp && info.hemi >= 0 && mesh!.hemi[i] !== info.hemi) continue;
        const v = toView(R, info.center, [info.pts[3 * i], info.pts[3 * i + 1], info.pts[3 * i + 2]]);
        mx = Math.max(mx, Math.abs(v[0]));
        my = Math.max(my, Math.abs(v[1]));
      }
      if (props.electrodes && elecIdx)
        for (const e of elecIdx) {
          const v = toView(R, info.center, [mesh!.electrodes.pos[3 * e], mesh!.electrodes.pos[3 * e + 1], mesh!.electrodes.pos[3 * e + 2]]);
          mx = Math.max(mx, Math.abs(v[0]) + 0.006);
          my = Math.max(my, Math.abs(v[1]) + 0.006);
        }
      mx *= 1.05;
      my *= 1.05;
      if (mx / my < viewAspect) mx = my * viewAspect;
      else my = mx / viewAspect;
      return [mx, my];
    },
    [viewInfo, showScalp, mesh, viewAspect, props.electrodes, elecIdx],
  );

  // Create the scene when visible
  useEffect(() => {
    if (!visible || !canvasRef.current || !mesh) return;
    try {
      sceneRef.current = new GLScene(canvasRef.current);
      setFailed(null);
      setSceneId((k) => k + 1);
    } catch (e) {
      setFailed('Your browser could not start WebGL, so this 3D view cannot be shown.');
      return;
    }
    return () => {
      sceneRef.current?.dispose();
      sceneRef.current = null;
      setCanvasKey((k) => k + 1); // a lost context cannot be revived: use a fresh canvas next time
    };
  }, [visible, mesh, canvasKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const draw = useCallback(() => {
    const sc = sceneRef.current;
    const cv = canvasRef.current;
    if (!sc || !cv || !viewInfo || width === 0) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = Math.round(width * dpr);
    const H = Math.round(height * dpr);
    if (cv.width !== W || cv.height !== H) {
      cv.width = W;
      cv.height = H;
    }
    const vw = W / columns;
    const vh = H / rows;
    const vps: Viewport[] = views.map((_, k) => {
      const R = rotRef.current[k];
      const [halfW, halfH] = fit(k, R);
      const col = k % columns;
      const row = Math.floor(k / columns);
      const items = [] as Viewport['items'];
      if (showBrain) items.push({ id: 'brain', range: viewInfo[k].range });
      if (markerGeom) items.push({ id: 'markers', ghost: 0.35, ambient: 0.5 });
      if (elecGeom) items.push({ id: 'elec', ambient: 0.5 });
      if (scalpGeom) items.push({ id: 'scalp', translucent: true, alpha: dark ? Math.min(1, scalpAlpha * 1.8) : scalpAlpha, ambient: 0.6 });
      return { x: Math.round(col * vw), y: Math.round(H - (row + 1) * vh), w: Math.round(vw), h: Math.round(vh), R, center: viewInfo[k].center, halfW, halfH, items };
    });
    sc.render(vps);
    overlayFn.current(vps, dpr);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [viewInfo, width, height, columns, rows, fit, showBrain, markerGeom, elecGeom, scalpGeom, scalpAlpha, viewsKey, dark]);

  const requestDraw = useCallback(() => {
    if (frame.current) return;
    frame.current = requestAnimationFrame(() => {
      frame.current = 0;
      draw();
    });
  }, [draw]);

  // Upload geometry and colours
  useEffect(() => {
    const sc = sceneRef.current;
    if (!sc || !brainGeom || !brainColors) return;
    sc.set('brain', { pos: brainGeom.pos, nrm: brainGeom.nrm, col: brainColors, idx: brainGeom.idx });
    requestDraw();
  }, [brainGeom, sceneId]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const sc = sceneRef.current;
    if (!sc || !brainColors) return;
    if (sc.has('brain')) sc.setColors('brain', brainColors);
    requestDraw();
  }, [brainColors]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const sc = sceneRef.current;
    if (!sc) return;
    for (const [id, g] of [['markers', markerGeom], ['elec', elecGeom], ['scalp', scalpGeom]] as const) {
      if (g) sc.set(id, g);
      else sc.delete(id);
    }
    requestDraw();
  }, [markerGeom, elecGeom, scalpGeom, sceneId]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    requestDraw();
  }, [requestDraw, width, height, visible, dark, sceneId]);

  // 2D overlay: labels
  const drawOverlay = (vps: Viewport[], dpr: number) => {
    const ov = overlayRef.current;
    const cv = canvasRef.current;
    if (!ov || !cv || !mesh || !brainGeom) return;
    if (ov.width !== cv.width || ov.height !== cv.height) {
      ov.width = cv.width;
      ov.height = cv.height;
    }
    const ctx = ov.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, ov.width, ov.height);
    const ink = getComputedStyle(wrapRef.current!).getPropertyValue('--fig-ink').trim() || '#222';
    const bg = getComputedStyle(wrapRef.current!).getPropertyValue('--bg').trim() || '#fff';
    const muted = getComputedStyle(wrapRef.current!).getPropertyValue('--text-muted').trim() || '#666';
    const fs = Math.round(11.5 * dpr);
    ctx.font = `${fs}px var(--font-sans, sans-serif)`;
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    const labels: { p: number[]; text: string; marker: boolean }[] = [];
    for (const m of props.markers ?? []) {
      if (!m.label) continue;
      const p = m.vertex !== undefined ? [brainGeom.pos[3 * m.vertex], brainGeom.pos[3 * m.vertex + 1], brainGeom.pos[3 * m.vertex + 2]] : m.pos;
      if (p) labels.push({ p, text: m.label, marker: true });
    }
    if (props.electrodes && elecIdx && props.electrodes.labels) {
      const want = props.electrodes.labels === true ? null : new Set(props.electrodes.labels.map((s) => s.toLowerCase()));
      elecIdx.forEach((e, k) => {
        const nm = props.electrodes!.names[k];
        if (want && !want.has(nm.toLowerCase())) return;
        labels.push({ p: [mesh.electrodes.pos[3 * e], mesh.electrodes.pos[3 * e + 1], mesh.electrodes.pos[3 * e + 2]], text: nm, marker: false });
      });
    }
    vps.forEach((vp, k) => {
      const top = ov.height - (vp.y + vp.h);
      ctx.save();
      ctx.beginPath();
      ctx.rect(vp.x, top, vp.w, vp.h);
      ctx.clip();
      // Brain vertices in this view, to hide marker labels that the cortex hides.
      const brainView: number[][] = [];
      const occluded = (v: number[]) => {
        if (!showBrain) return false;
        if (!brainView.length) {
          const P = brainGeom.pos;
          for (let i = 0; i < P.length; i += 3) brainView.push(Array.from(toView(vp.R, vp.center, [P[i], P[i + 1], P[i + 2]])));
        }
        const r2 = 0.0025 ** 2;
        for (const b of brainView) if (b[2] > v[2] + 0.005 && (b[0] - v[0]) ** 2 + (b[1] - v[1]) ** 2 < r2) return true;
        return false;
      };
      for (const l of labels) {
        const v = toView(vp.R, vp.center, l.p);
        const isMarker = l.marker;
        // Electrode labels only when facing the viewer; marker labels only when not behind the cortex.
        if (!isMarker && props.electrodes && v[2] < -0.01) continue;
        if (isMarker && occluded(v)) continue;
        const sx = vp.x + ((v[0] / vp.halfW + 1) / 2) * vp.w;
        const sy = top + ((1 - v[1] / vp.halfH) / 2) * vp.h;
        const tx = sx + 7 * dpr;
        ctx.lineWidth = 3 * dpr;
        ctx.strokeStyle = bg;
        ctx.strokeText(l.text, tx, sy);
        ctx.fillStyle = ink;
        ctx.fillText(l.text, tx, sy);
      }
      if (props.viewLabels ?? views.length > 1) {
        ctx.fillStyle = muted;
        ctx.textBaseline = 'top';
        ctx.fillText(VIEW_NAMES[views[k]], vp.x + 6 * dpr, top + 4 * dpr);
        ctx.textBaseline = 'middle';
      }
      ctx.restore();
    });
  };

  const overlayFn = useRef(drawOverlay);
  overlayFn.current = drawOverlay;

  // Pointer interaction
  const drag = useRef<{ k: number; x: number; y: number; moved: number; id: number } | null>(null);
  const viewportAt = (clientX: number, clientY: number) => {
    const rect = canvasRef.current!.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const col = Math.min(columns - 1, Math.max(0, Math.floor((x / rect.width) * columns)));
    const row = Math.min(rows - 1, Math.max(0, Math.floor((y / rect.height) * rows)));
    const k = row * columns + col;
    const lx = (x - (col * rect.width) / columns) / (rect.width / columns);
    const ly = (y - (row * rect.height) / rows) / (rect.height / rows);
    return { k: Math.min(k, views.length - 1), lx, ly };
  };
  const onPointerDown = (e: React.PointerEvent) => {
    if (!sceneRef.current) return;
    const { k } = viewportAt(e.clientX, e.clientY);
    drag.current = { k, x: e.clientX, y: e.clientY, moved: 0, id: e.pointerId };
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d || d.id !== e.pointerId) return;
    const dx = e.clientX - d.x;
    const dy = e.clientY - d.y;
    d.moved += Math.abs(dx) + Math.abs(dy);
    d.x = e.clientX;
    d.y = e.clientY;
    if (!rotatable || d.moved < 4) return;
    if (d.moved >= 4 && !(e.target as Element).hasPointerCapture?.(e.pointerId)) (e.target as Element).setPointerCapture?.(e.pointerId);
    rotRef.current[d.k] = rotateView(rotRef.current[d.k], dx * 0.01, dy * 0.01);
    requestDraw();
  };
  const onPointerUp = (e: React.PointerEvent) => {
    const d = drag.current;
    drag.current = null;
    if (!d || d.moved >= 4 || !props.onPick || !mesh || !brainGeom || !viewInfo) return;
    const { k, lx, ly } = viewportAt(e.clientX, e.clientY);
    const R = rotRef.current[k];
    const [halfW, halfH] = fit(k, R);
    const vx = (lx * 2 - 1) * halfW;
    const vy = (1 - ly * 2) * halfH;
    const v = pickVertex(R, viewInfo[k].center, brainGeom.pos, mesh.tris, viewInfo[k].range, vx, vy);
    if (v >= 0) props.onPick(v);
  };
  const resetViews = () => {
    rotRef.current = views.map((v) => viewMatrix(v));
    requestDraw();
  };

  const cb = props.colorbar === undefined ? (values && !props.atlas ? {} : false) : props.colorbar;

  return (
    <div className="brainview" ref={wrapRef} style={{ maxWidth: props.maxWidth }}>
      <div className="brainview-stage" style={{ height: height || undefined, aspectRatio: height ? undefined : `${columns * viewAspect} / ${rows}` }}>
        {!mesh && <div className="brainview-msg">Loading the template brain…</div>}
        {failed && <div className="brainview-msg">{failed}</div>}
        <canvas
          key={canvasKey}
          ref={canvasRef}
          role="img"
          aria-label={props.ariaLabel ?? 'Interactive 3D view of the cortex'}
          style={{ width: '100%', height: '100%', touchAction: rotatable ? 'pan-y' : 'auto', cursor: props.onPick ? 'pointer' : rotatable ? 'grab' : 'default' }}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={() => (drag.current = null)}
          onDoubleClick={resetViews}
        />
        <canvas ref={overlayRef} className="brainview-overlay" aria-hidden="true" />
      </div>
      {cb && values && <Colorbar colormap={colormap} limits={limits} threshold={props.threshold} unit={cb.unit} label={cb.label} format={cb.format} />}
      {rotatable && mesh && <p className="brainview-hint">{props.onPick ? 'Click the cortex to pick a source. ' : ''}Drag to rotate, double-click to reset.</p>}
    </div>
  );
}

const nbCache = new WeakMap<SourceMesh, number[][]>();
function neighbours(mesh: SourceMesh): number[][] {
  let nb = nbCache.get(mesh);
  if (!nb) {
    const s: Set<number>[] = Array.from({ length: mesh.nVertices }, () => new Set<number>());
    for (let i = 0; i < mesh.tris.length; i += 3) {
      const [a, b, c] = [mesh.tris[i], mesh.tris[i + 1], mesh.tris[i + 2]];
      s[a].add(b).add(c);
      s[b].add(a).add(c);
      s[c].add(a).add(b);
    }
    nb = s.map((x) => [...x]);
    nbCache.set(mesh, nb);
  }
  return nb;
}

/** Horizontal colour bar; values below the threshold are drawn as plain cortex grey. */
/** True on narrow screens (≤ 560 px), where several views are laid out two per row. */
function useNarrow(): boolean {
  const q = '(max-width: 560px)';
  const [narrow, setNarrow] = useState(false);
  useEffect(() => {
    const m = window.matchMedia(q);
    const on = () => setNarrow(m.matches);
    on();
    m.addEventListener('change', on);
    return () => m.removeEventListener('change', on);
  }, []);
  return narrow;
}

export function Colorbar(props: { colormap: 'diverging' | 'sequential'; limits: [number, number]; threshold?: number; unit?: string; label?: string; format?: (v: number) => string }) {
  const { colormap, limits, threshold } = props;
  const [lo, hi] = limits;
  const map = colormap === 'diverging' ? colormaps.rdbu : colormaps.viridis;
  const fmt = props.format ?? ((v: number) => (Math.abs(v) >= 100 || v === 0 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toPrecision(2)));
  const stops: string[] = [];
  const N = 32;
  for (let i = 0; i <= N; i++) {
    const t = i / N;
    const v = lo + t * (hi - lo);
    const below = threshold !== undefined && (colormap === 'diverging' ? Math.abs(v) < threshold : v < threshold);
    const k = Math.round(t * 255);
    const c = below ? 'var(--bg-muted)' : `rgb(${map[k * 3]},${map[k * 3 + 1]},${map[k * 3 + 2]})`;
    stops.push(`${c} ${(t * 100).toFixed(1)}%`);
  }
  const ticks = colormap === 'diverging' ? [lo, 0, hi] : [lo, hi];
  return (
    <div className="brainview-cbar">
      {props.label && <span className="brainview-cbar-label">{props.label}</span>}
      <div className="brainview-cbar-body">
        <div className="brainview-cbar-bar" style={{ background: `linear-gradient(to right, ${stops.join(', ')})` }} />
        <div className="brainview-cbar-ticks">
          {ticks.map((t, i) => (
            <span key={i} style={{ left: `${((t - lo) / (hi - lo || 1)) * 100}%` }}>
              {fmt(t)}
              {i === ticks.length - 1 && props.unit ? ` ${props.unit}` : ''}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}

/** Scalp, electrodes and (optionally) the brain inside, e.g. to show a montage. */
export function HeadView(props: Omit<BrainViewProps, 'showScalp'> & { montage?: string[] }) {
  const electrodes = props.electrodes ?? (props.montage ? { names: props.montage } : undefined);
  return <BrainView views={['lateral-left']} {...props} electrodes={electrodes} showScalp scalpAlpha={props.scalpAlpha ?? 0.3} />;
}
