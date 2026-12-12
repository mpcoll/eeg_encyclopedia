/**
 * Rank, seen two ways. Top: three simulated channels (Fz, Cz, Pz) as a point cloud that can be rotated;
 * with independent channels it fills a volume, and after an average reference, an interpolation or the
 * removal of an ICA component it lies flat on a plane (rank 2). A gel bridge makes it a thin pancake:
 * rank 3 by numpy's tolerance, 2 by a looser one. Bottom: the 30 singular values of a real ERP CORE
 * recording after five preprocessing histories, with the cliff at the rank.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { loadErpcoreRaw, type ErpcoreRaw } from "../../../lib/data/erpcoreRaw";
import type { Vec3 } from "../../../lib/dsp/sphereEEG";
import {
  CLOUD_CHANNELS,
  CLOUD_N,
  EPS,
  rankOf,
  simulateCloud,
  type CloudKind,
} from "../../../lib/dsp/rank";
import { Slider } from "../ui";
import { useWidth } from '../plotFit';
import CodeBlock from "../CodeBlock";
import { rankCode } from "./code/referencing";
import {
  caseData,
  rankResult,
  RANK_CASES,
  RANK_CASE_LABEL,
  RANK_INTERP,
  type IcaMatrices,
  type RankCase,
} from "./rkReal";

const BASE = import.meta.env.BASE_URL.replace(/\/$/, "");

const CLOUD_LABEL: Record<CloudKind, string> = {
  independent: "Independent",
  average: "Average reference",
  interpolated: "Cz interpolated",
  bridged: "Fz and Cz bridged",
  ica: "One IC removed",
};
const CLOUD_KINDS = Object.keys(CLOUD_LABEL) as CloudKind[];
const NUMPY_LOG_TOL = Math.log10(CLOUD_N * EPS); // numpy's default for a 3 × 400 matrix, relative to s1

type M3 = number[][];
const mul = (A: M3, B: M3): M3 =>
  A.map((r) =>
    [0, 1, 2].map((j) => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]),
  );
const rotX = (a: number): M3 => [
  [1, 0, 0],
  [0, Math.cos(a), -Math.sin(a)],
  [0, Math.sin(a), Math.cos(a)],
];
const rotZ = (a: number): M3 => [
  [Math.cos(a), -Math.sin(a), 0],
  [Math.sin(a), Math.cos(a), 0],
  [0, 0, 1],
];
const DEFAULT_VIEW = mul(rotX(-0.75), rotZ(-1.92)); // every case’s third direction is well away from the line of sight

/** Superscript exponent notation: 1.5×10⁻¹⁶. */
function sci(v: number, digits = 2): string {
  if (v === 0) return "0";
  if (v >= 0.01) return v.toFixed(digits);
  const e = Math.floor(Math.log10(v));
  const m = v / 10 ** e;
  const sup = String(e)
    .replace("-", "⁻")
    .replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(d)]);
  return `${m.toFixed(1)}×10${sup}`;
}

function useThemeColors() {
  const [c, setC] = useState({
    accent: "#2563eb",
    muted: "#5b6070",
    text: "#1d1f23",
    pit: "#c2410c",
    border: "#ddd",
  });
  useEffect(() => {
    const el = document.documentElement;
    const upd = () => {
      const cs = getComputedStyle(el);
      const g = (n: string, f: string) => cs.getPropertyValue(n).trim() || f;
      setC({
        accent: g("--accent", "#2563eb"),
        muted: g("--text-muted", "#5b6070"),
        text: g("--text", "#1d1f23"),
        pit: g("--c-pitfall", "#c2410c"),
        border: g("--border", "#ddd"),
      });
    };
    upd();
    const mo = new MutationObserver(upd);
    mo.observe(el, {
      attributes: true,
      attributeFilter: ["data-theme", "class"],
    });
    const mq = matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener("change", upd);
    return () => {
      mo.disconnect();
      mq.removeEventListener("change", upd);
    };
  }, []);
  return c;
}

/** Segmented control whose buttons wrap on narrow screens. */
function WrapSeg<T extends string>(props: {
  label: string;
  options: { value: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div>
      <div className="demo-sub">{props.label}</div>
      <div
        className="demo-seg"
        role="group"
        aria-label={props.label}
        style={{ display: "flex", flexWrap: "wrap", fontSize: "0.8rem" }}
      >
        {props.options.map((o) => (
          <button
            key={o.value}
            type="button"
            aria-pressed={o.value === props.value}
            onClick={() => props.onChange(o.value)}
            style={{ padding: "0.3rem 0.55rem" }}
          >
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}

/* ---------------- 3D cloud ---------------- */

function Cloud3D(props: {
  kind: CloudKind;
  view: M3;
  setView: (v: M3) => void;
  flat: boolean;
}) {
  const { kind, view, setView, flat } = props;
  const cloud = useMemo(() => simulateCloud(kind), [kind]);
  const colors = useThemeColors();
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [w, setW] = useState(360);
  const drag = useRef<{ x: number; y: number; v: M3 } | null>(null);

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() =>
      setW(Math.max(220, Math.min(460, el.clientWidth))),
    );
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const cv = canvas.current;
    if (!cv) return;
    const h = Math.round(w * 0.9);
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
    cv.style.width = `${w}px`;
    cv.style.height = `${h}px`;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const { x, s, dirs } = cloud;
    const n = x[0].length;
    const mu = x.map((c) => c.reduce((a, b) => a + b, 0) / n);
    const sd = Array.from(s).map((v) => v / Math.sqrt(n));
    const L = 2.6 * sd[0];
    const radii = Array.from({ length: n }, (_, t) =>
      Math.hypot(x[0][t] - mu[0], x[1][t] - mu[1], x[2][t] - mu[2]),
    ).sort((a, b) => a - b);
    const scale =
      (0.43 * Math.min(w, h)) / Math.max(L, radii[Math.floor(0.99 * (n - 1))]);
    const cx = w / 2;
    const cy = h / 2;
    const proj = (p: number[]) => {
      const q = [0, 1, 2].map(
        (i) => view[i][0] * p[0] + view[i][1] * p[1] + view[i][2] * p[2],
      );
      return { X: cx + q[0] * scale, Y: cy - q[2] * scale, depth: q[1] };
    };
    const line = (
      a: number[],
      b: number[],
      color: string,
      width = 1,
      dash: number[] = [],
    ) => {
      const A = proj(a);
      const B = proj(b);
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(A.X, A.Y);
      ctx.lineTo(B.X, B.Y);
      ctx.stroke();
      ctx.setLineDash([]);
    };
    const label = (p: number[], text: string, color: string, bold = false) => {
      const P = proj(p);
      ctx.font = `${bold ? "600 " : ""}12px system-ui, sans-serif`;
      ctx.fillStyle = color;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(text, P.X, P.Y);
    };
    // channel axes
    CLOUD_CHANNELS.forEach((name, i) => {
      const e = [0, 0, 0];
      e[i] = L;
      const ne = e.map((v) => -v);
      line(ne, e, colors.muted, 1, [3, 3]);
      label(
        e.map((v) => v * 1.1),
        name,
        colors.muted,
        true,
      );
    });
    // best-fitting plane (first two principal directions, ±2.2 SD)
    const a = 2.2 * sd[0];
    const b = 2.2 * Math.max(sd[1], 0.15 * sd[0]);
    const corners = [
      [a, b],
      [a, -b],
      [-a, -b],
      [-a, b],
    ].map(([u, v]) =>
      proj([0, 1, 2].map((k) => u * dirs[0][k] + v * dirs[1][k])),
    );
    ctx.beginPath();
    corners.forEach((c, i) =>
      i ? ctx.lineTo(c.X, c.Y) : ctx.moveTo(c.X, c.Y),
    );
    ctx.closePath();
    ctx.globalAlpha = 0.12;
    ctx.fillStyle = colors.accent;
    ctx.fill();
    ctx.globalAlpha = 0.5;
    ctx.strokeStyle = colors.accent;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.globalAlpha = 1;
    // points, back to front
    const pts = Array.from({ length: n }, (_, t) =>
      proj([x[0][t] - mu[0], x[1][t] - mu[1], x[2][t] - mu[2]]),
    ).sort((p, q) => p.depth - q.depth);
    const dmax = Math.max(...pts.map((p) => Math.abs(p.depth)), 1e-9);
    ctx.fillStyle = colors.accent;
    for (const p of pts) {
      ctx.globalAlpha = 0.45 + 0.4 * (0.5 - (0.5 * p.depth) / dmax);
      ctx.beginPath();
      ctx.arc(p.X, p.Y, 2.1, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    // third direction
    const tip = dirs[2].map((v) => v * 0.85 * L);
    line([0, 0, 0], tip, colors.pit, 2);
    label(
      dirs[2].map((v) => v * 1.0 * L),
      flat ? "no variance" : "least variance",
      colors.pit,
      true,
    );
  }, [cloud, view, w, colors, flat]);

  const onDown = (e: React.PointerEvent) => {
    drag.current = { x: e.clientX, y: e.clientY, v: view };
    (e.target as Element).setPointerCapture(e.pointerId);
  };
  const onMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const dx = (e.clientX - d.x) / 120;
    const dy = (e.clientY - d.y) / 120;
    setView(mul(rotX(-dy), mul(rotZ(dx), d.v)));
  };
  const onUp = () => {
    drag.current = null;
  };
  return (
    <div ref={wrap} style={{ width: "100%", minWidth: 0 }}>
      <canvas
        ref={canvas}
        role="img"
        aria-label={`Point cloud of ${CLOUD_N} samples of Fz, Cz and Pz: ${CLOUD_LABEL[kind]}. Drag to rotate.`}
        style={{
          display: "block",
          margin: "0 auto",
          touchAction: "none",
          cursor: "grab",
        }}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
      />
    </div>
  );
}

/* ---------------- singular value plots ---------------- */

const LOG_MIN = -17;

function SvPlot(props: {
  s: ArrayLike<number>;
  tolRel: number;
  width?: number;
  height?: number;
  labels?: boolean;
  title: string;
}) {
  const { s, tolRel, labels } = props;
  const W = props.width ?? 300;
  const H = props.height ?? 260;
  const m = { top: 14, right: 10, bottom: 34, left: 52 };
  const pw = W - m.left - m.right;
  const ph = H - m.top - m.bottom;
  const k = s.length;
  const rel = Array.from(s).map((v) => v / s[0]);
  const y = (v: number) =>
    m.top +
    ((0 - Math.max(LOG_MIN, Math.log10(Math.max(v, 1e-300)))) / -LOG_MIN) * ph;
  const bw = pw / k;
  const ticks = [0, -4, -8, -12, -16];
  const tolY = y(tolRel);
  // The "tolerance" label goes just above its line at the right, unless a bar's value label is there:
  // then above it between the first two bars, or below it (about 6 units per character).
  const valueBoxes = labels
    ? rel.map((v, i) => {
        const half = (sci(v).length * 6.2) / 2 + 2;
        const cx = m.left + i * bw + bw / 2;
        return [cx - half, y(v) - 15, cx + half, y(v) - 1];
      })
    : [];
  const tolW = 52;
  const tolSpots: { x: number; y: number; anchor: "end" | "middle" }[] = [
    { x: W - m.right - 2, y: tolY - 4, anchor: "end" },
    { x: m.left + bw, y: tolY - 4, anchor: "middle" },
    { x: W - m.right - 2, y: tolY + 12, anchor: "end" },
  ];
  const hits = (p: (typeof tolSpots)[number]) => {
    const x0 = p.anchor === "end" ? p.x - tolW : p.x - tolW / 2;
    return valueBoxes.some(([a, b, c, d]) => x0 < c && x0 + tolW > a && p.y - 10 < d && p.y + 2 > b);
  };
  const tolAt =
    tolSpots.find((p) => !hits(p) && p.y + 2 < m.top + ph + 12 && p.y - 10 > 0) ?? tolSpots[0];
  return (
    <svg
      className="demo-plot"
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={props.title}
      style={{ width: "100%", maxWidth: W }}
    >
      {ticks.map((t) => (
        <g key={t}>
          <line
            className="grid"
            x1={m.left}
            x2={W - m.right}
            y1={y(10 ** t)}
            y2={y(10 ** t)}
          />
          <text
            className="tick"
            x={m.left - 6}
            y={y(10 ** t) + 4}
            textAnchor="end"
          >
            {t === 0 ? "1" : sci(10 ** t).replace("1.0×", "")}
          </text>
        </g>
      ))}
      <rect
        x={m.left}
        y={tolY}
        width={pw}
        height={Math.max(0, m.top + ph - tolY)}
        fill="var(--c-pitfall)"
        opacity={0.07}
      />
      {rel.map((v, i) => {
        const kept = v > tolRel;
        const x0 = m.left + i * bw;
        const top = y(v);
        return (
          <g key={i}>
            <rect
              x={x0 + bw * (k > 5 ? 0.15 : 0.25)}
              width={bw * (k > 5 ? 0.7 : 0.5)}
              y={top}
              height={Math.max(1, m.top + ph - top)}
              fill={kept ? "var(--accent)" : "var(--c-pitfall)"}
              opacity={kept ? 0.85 : 0.9}
            />
            {labels && (
              <text
                className="tick"
                x={x0 + bw / 2}
                y={top - 4}
                textAnchor="middle"
                style={{ fill: kept ? "var(--text)" : "var(--c-pitfall)" }}
              >
                {sci(v)}
              </text>
            )}
            {(k <= 5 || (i + 1) % 5 === 0 || i === 0) && (
              <text
                className="tick"
                x={x0 + bw / 2}
                y={H - m.bottom + 14}
                textAnchor="middle"
              >
                {k <= 5 ? `s${"₁₂₃₄₅"[i]}` : i + 1}
              </text>
            )}
          </g>
        );
      })}
      <line
        x1={m.left}
        x2={W - m.right}
        y1={tolY}
        y2={tolY}
        stroke="var(--c-pitfall)"
        strokeDasharray="5 3"
        strokeWidth={1.3}
      />
      <text
        className="tick"
        x={tolAt.x}
        y={tolAt.y}
        textAnchor={tolAt.anchor}
        style={{
          fill: "var(--c-pitfall)",
          paintOrder: "stroke",
          stroke: "var(--bg-elev)",
          strokeWidth: 3,
        }}
      >
        tolerance
      </text>
      <line
        className="axis"
        x1={m.left}
        x2={m.left}
        y1={m.top}
        y2={m.top + ph}
      />
      <text className="label" x={m.left + pw / 2} y={H - 4} textAnchor="middle">
        {k <= 5 ? "singular value" : "direction (sorted by variance)"}
      </text>
      <text
        transform={`translate(13 ${m.top + ph / 2}) rotate(-90)`}
        className="label"
        textAnchor="middle"
      >
        relative to the largest
      </text>
    </svg>
  );
}

/* ---------------- the demo ---------------- */

export default function RKRank() {
  const [kind, setKind] = useState<CloudKind>("average");
  const [logTol, setLogTol] = useState(NUMPY_LOG_TOL);
  const [view, setView] = useState<M3>(DEFAULT_VIEW);
  // computed after mount only: the rounding-level singular values may differ in their last digits
  // between the server's and the browser's JavaScript engines, which would break hydration
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const cloud = useMemo(() => simulateCloud(kind), [kind]);
  const tolRel = 10 ** logTol;
  const r3 = rankOf(cloud.s, tolRel * cloud.s[0]);

  const [svRef, svW] = useWidth(240, 340, 300);
  const [realRef, realW] = useWidth(300, 680, 640);
  const [rc, setRc] = useState<RankCase>("average");
  const [data, setData] = useState<{
    raw: ErpcoreRaw;
    ica: IcaMatrices;
  } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    Promise.all([
      loadErpcoreRaw("typical"),
      fetch(`${BASE}/data/erpcore_ica.json`).then((r) => {
        if (!r.ok) throw new Error(`erpcore_ica.json: HTTP ${r.status}`);
        return r.json() as Promise<IcaMatrices>;
      }),
    ])
      .then(([raw, ica]) => alive && setData({ raw, ica }))
      .catch((e) => alive && setErr(String(e)));
    return () => {
      alive = false;
    };
  }, []);
  const real = useMemo(() => {
    if (!data) return null;
    const names = data.raw.meta.channels.slice(0, 30);
    const y = caseData(
      rc,
      data.raw.data.slice(0, 30),
      names,
      (data.raw.meta.u ?? []) as Vec3[],
      data.ica,
    );
    return { ...rankResult(y), n: y[0].length };
  }, [data, rc]);

  const edgeOn = () => {
    const [d0, d1, d2] = cloud.dirs;
    // rows: screen x = first axis, depth = second axis, screen up = the third (missing) direction
    const det =
      d0[0] * (d1[1] * d2[2] - d1[2] * d2[1]) -
      d0[1] * (d1[0] * d2[2] - d1[2] * d2[0]) +
      d0[2] * (d1[0] * d2[1] - d1[1] * d2[0]);
    setView([d0, det > 0 ? d1 : d1.map((v) => -v), d2]);
  };

  const s3 = cloud.s[2] / cloud.s[0];
  const cloudText =
    r3 === 3
      ? kind === "bridged" && s3 < 0.05
        ? `rank 3 at this tolerance, but s₃ is only ${sci(s3)} of s₁: the cloud is a thin pancake, and two channels carry almost the same signal`
        : `rank 3: the points fill a volume; every channel adds a direction of its own`
      : `rank ${r3}: the points lie ${r3 === 2 ? "on a plane" : "on a line"}; s₃ = ${sci(s3)} of s₁ is rounding error, so one channel is a combination of the others`;

  const dropped = real ? 30 - real.rank : 0;
  return (
    <div>
      <div className="demo-panel-title">
        Three channels: the shape of the data
      </div>
      <div className="demo-controls">
        <WrapSeg
          label="Channels"
          options={CLOUD_KINDS.map((k) => ({
            value: k,
            label: CLOUD_LABEL[k],
          }))}
          value={kind}
          onChange={setKind}
        />
      </div>
      <div className="demo-pair" style={{ marginTop: "0.4rem" }}>
        <div>
          <Cloud3D kind={kind} view={view} setView={setView} flat={r3 < 3} />
          <div
            style={{
              display: "flex",
              gap: "0.4rem",
              flexWrap: "wrap",
              marginTop: "0.3rem",
            }}
          >
            <button type="button" className="demo-button" onClick={edgeOn}>
              View the plane edge-on
            </button>
            <button
              type="button"
              className="demo-button"
              onClick={() => setView(DEFAULT_VIEW)}
            >
              Reset view
            </button>
          </div>
          <p className="brainview-hint">
            Drag to rotate. Each dot is one sample: its position gives the
            voltages at Fz, Cz and Pz.
          </p>
        </div>
        <div ref={svRef}>
          {ready ? (
            <SvPlot
              s={cloud.s}
              tolRel={tolRel}
              labels
              title="Singular values of the three simulated channels, relative to the largest, on a log scale"
              width={svW}
              height={250}
            />
          ) : (
            <div style={{ height: 250 }} />
          )}
          <Slider
            label="Tolerance (fraction of s₁)"
            min={-16}
            max={-0.5}
            step={0.05}
            value={logTol}
            format={(v) => sci(10 ** v)}
            onChange={setLogTol}
          />
          <button
            type="button"
            className="demo-button"
            onClick={() => setLogTol(NUMPY_LOG_TOL)}
          >
            numpy’s default ({sci(10 ** NUMPY_LOG_TOL)})
          </button>
        </div>
      </div>
      <div className="demo-readout">
        <span>{ready ? cloudText : "\u00a0"}</span>
      </div>

      <div className="demo-panel-title" style={{ marginTop: "1.2rem" }}>
        Thirty channels: a real recording
      </div>
      <div className="demo-controls">
        <WrapSeg
          label="Preprocessing"
          options={RANK_CASES.map((c) => ({
            value: c,
            label: RANK_CASE_LABEL[c],
          }))}
          value={rc}
          onChange={setRc}
        />
      </div>
      {err && <p className="demo-note">Could not load the recording: {err}</p>}
      {!real && !err && (
        <p className="demo-note">Loading the recording (2.5 MB)…</p>
      )}
      <div ref={realRef} style={{ width: "100%" }} />
      {real && (
        <>
          <SvPlot
            s={real.s}
            tolRel={real.tol / real.s[0]}
            width={realW}
            height={realW < 420 ? 220 : 250}
            title="Singular values of the 30 scalp channels, relative to the largest, on a log scale"
          />
          <div className="demo-readout">
            <span>
              rank <b>{real.rank}</b> of 30 channels
            </span>
            <span>
              {dropped === 0 ? (
                "no direction without variance"
              ) : (
                <>
                  <b>{dropped}</b> {dropped === 1 ? "direction" : "directions"}{" "}
                  at rounding level (largest{" "}
                  {sci(real.s[real.rank] / real.s[0], 1)})
                </>
              )}
            </span>
            <span>
              ICA can find at most <b>{real.rank}</b> components
            </span>
          </div>
        </>
      )}
      <p className="demo-note">
        Top: simulated (µV); the shaded plane spans the two directions of
        largest variance, the orange arrow is the third. Bottom: the two
        interpolated channels ({RANK_INTERP.join(" and ")}) were not bad, they
        illustrate the arithmetic; the removed components are the three that
        ICLabel calls eye components in the stored ICA of this recording.
        Tolerance as in numpy.linalg.matrix_rank: largest singular value ×
        number of samples × machine epsilon.
      </p>
      <CodeBlock
        code={rankCode()}
        title="numpy and MNE-Python: the same ranks"
      />
    </div>
  );
}
