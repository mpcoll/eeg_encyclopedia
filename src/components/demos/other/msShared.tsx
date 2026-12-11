/**
 * Shared pieces of the microstate demos: compact topographic maps, class colours,
 * matching of a clustering's classes to the group maps A-D, and a GFP trace whose
 * background shows the back-fitted class of every sample.
 */
import { useEffect, useMemo, useState } from "react";
import { colormaps } from "../../../lib/dsp/colormaps";
import type { SourceMesh } from "../../../lib/data/sourceModel";
import { scalpInterpolator } from "../../source/ScalpMap";
import { GRID } from "../foundations/HeadMap";
import { corr } from "../../../lib/dsp/microstates";
import { niceTicks } from "../ui";

/** Okabe-Ito colours (readable on light and dark backgrounds). */
export const MS_COLORS = [
  "#0072B2",
  "#E69F00",
  "#009E73",
  "#CC79A7",
  "#56B4E9",
  "#D55E00",
  "#a39a2b",
  "#8a8a8a",
];

/** Small scalp map (no colour bar: microstate maps have no unit and no polarity). */
export function MSMap(props: {
  mesh: SourceMesh;
  channels: string[];
  values: ArrayLike<number>;
  label: string;
  sub?: string;
  color?: string;
  size?: number;
}) {
  const { mesh, channels, values, label, sub, color } = props;
  const W = useMemo(() => scalpInterpolator(mesh, channels), [mesh, channels]);
  const [href, setHref] = useState("");
  useEffect(() => {
    let vmax = 0;
    for (let i = 0; i < values.length; i++)
      vmax = Math.max(vmax, Math.abs(values[i]));
    const canvas = document.createElement("canvas");
    canvas.width = GRID;
    canvas.height = GRID;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(GRID, GRID);
    const map = colormaps.rdbu;
    for (let i = 0; i < GRID * GRID; i++) {
      const w = W[i];
      const o = i * 4;
      if (!w) continue;
      let v = 0;
      for (let c = 0; c < w.length; c++) v += w[c] * values[c];
      const k = Math.max(
        0,
        Math.min(255, Math.round(((v + vmax) / (2 * vmax || 1)) * 255)),
      );
      img.data[o] = map[k * 3];
      img.data[o + 1] = map[k * 3 + 1];
      img.data[o + 2] = map[k * 3 + 2];
      img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    setHref(canvas.toDataURL());
  }, [W, values]);
  const R = 50;
  const head = R * (90 / 120);
  const cx = 56;
  const cy = 24 + R;
  return (
    <svg
      className="demo-plot"
      viewBox="0 0 112 134"
      style={{ maxWidth: props.size ?? 120 }}
      role="img"
      aria-label={`Map ${label}`}
    >
      <rect
        x={1}
        y={1}
        width={110}
        height={20}
        rx={4}
        fill={color ?? "transparent"}
        opacity={color ? 0.9 : 0}
      />
      <text
        x={cx}
        y={15}
        textAnchor="middle"
        style={{
          fontSize: 12,
          fontWeight: 700,
          fill: color ? "#fff" : "var(--text)",
          fontFamily: "var(--font-sans)",
        }}
      >
        {label}
      </text>
      {href && (
        <image href={href} x={cx - R} y={cy - R} width={2 * R} height={2 * R} />
      )}
      <circle
        cx={cx}
        cy={cy}
        r={head}
        fill="none"
        stroke="var(--text)"
        strokeWidth={1.2}
      />
      <path
        d={`M ${cx - 6} ${cy - head + 1} L ${cx} ${cy - head - 7} L ${cx + 6} ${cy - head + 1}`}
        fill="none"
        stroke="var(--text)"
        strokeWidth={1.2}
      />
      {sub && (
        <text x={cx} y={130} textAnchor="middle" className="tick">
          {sub}
        </text>
      )}
    </svg>
  );
}

/**
 * Match the k classes of a fit to the group maps (|r|, polarity ignored), maximizing the total
 * |r| over injective assignments. Returns for each class the group index (or -1), the signed r,
 * and an order that lists matched classes A, B, C, D first.
 */
export function matchToGroup(
  maps: Float64Array,
  group: number[][],
  nCh: number,
) {
  const k = maps.length / nCh;
  const g = group.length;
  const r = Array.from({ length: k }, (_, i) =>
    group.map((gm) => corr(maps, gm, i * nCh, 0, nCh)),
  );
  let best = -1;
  let bestAssign: number[] = [];
  const assign = new Array<number>(g).fill(-1);
  const used = new Array<boolean>(k).fill(false);
  const nMatch = Math.min(k, g);
  // assign group maps 0..g-1 to distinct classes (or none when k < g)
  const rec = (j: number, total: number, matched: number) => {
    if (j === g) {
      if (matched === nMatch && total > best) {
        best = total;
        bestAssign = assign.slice();
      }
      return;
    }
    if (g - j > nMatch - matched) {
      assign[j] = -1;
      rec(j + 1, total, matched);
    }
    for (let i = 0; i < k; i++) {
      if (used[i]) continue;
      used[i] = true;
      assign[j] = i;
      rec(j + 1, total + Math.abs(r[i][j]), matched + 1);
      used[i] = false;
    }
    assign[j] = -1;
  };
  rec(0, 0, 0);
  const groupOf = new Array<number>(k).fill(-1);
  bestAssign.forEach((i, j) => i >= 0 && (groupOf[i] = j));
  const order = [
    ...bestAssign.filter((i) => i >= 0),
    ...Array.from({ length: k }, (_, i) => i).filter((i) => groupOf[i] < 0),
  ];
  const signedR = groupOf.map((j, i) => (j >= 0 ? r[i][j] : 0));
  return { groupOf, signedR, order };
}

/** GFP trace over a window, background coloured by class, bad stretches hatched, optional peak dots. */
export function GfpTrace(props: {
  gfp: Float64Array;
  labels?: Int32Array;
  colorOf?: (label: number) => string;
  mask?: Uint8Array;
  peaks?: number[];
  sfreq: number;
  t0: number;
  t1: number;
  yMax?: number;
  height?: number;
  title?: string;
}) {
  const { gfp, labels, mask, peaks, sfreq, t0, t1 } = props;
  const W = 860;
  const H = props.height ?? 200;
  const m = { l: 46, r: 10, t: props.title ? 24 : 8, b: 34 };
  const i0 = Math.max(0, Math.floor(t0 * sfreq));
  const i1 = Math.min(gfp.length, Math.ceil(t1 * sfreq));
  let ym = props.yMax ?? 0;
  if (!props.yMax) for (let i = i0; i < i1; i++) ym = Math.max(ym, gfp[i]);
  ym = ym || 1;
  const x = (i: number) =>
    m.l + ((i / sfreq - t0) / (t1 - t0)) * (W - m.l - m.r);
  const y = (v: number) => H - m.b - (Math.min(v, ym) / ym) * (H - m.t - m.b);
  const rects: { a: number; b: number; fill: string; op: number }[] = [];
  for (let i = i0; i < i1;) {
    let j = i;
    const bad = mask && !mask[i];
    const lab = labels ? labels[i] : -2;
    while (
      j < i1 &&
      (mask && !mask[j]) === bad &&
      (labels ? labels[j] : -2) === lab
    )
      j++;
    if (bad) rects.push({ a: i, b: j, fill: "url(#ms-hatch)", op: 1 });
    else if (labels && lab >= 0 && props.colorOf)
      rects.push({ a: i, b: j, fill: props.colorOf(lab), op: 0.55 });
    i = j;
  }
  let d = "";
  for (let i = i0; i < i1; i++)
    d += `${i === i0 ? "M" : "L"}${x(i).toFixed(1)},${y(gfp[i]).toFixed(1)}`;
  const xt = niceTicks(t0, t1, 8);
  const yt = niceTicks(0, ym, 4);
  return (
    <div style={{ overflowX: "auto" }}>
      <svg
        className="demo-plot"
        viewBox={`0 0 ${W} ${H}`}
        style={{ minWidth: 620 }}
        role="img"
        aria-label={props.title ?? "Global field power"}
      >
        <defs>
          <pattern
            id="ms-hatch"
            width="6"
            height="6"
            patternUnits="userSpaceOnUse"
            patternTransform="rotate(45)"
          >
            <rect width="6" height="6" fill="var(--bg-subtle, transparent)" />
            <line
              x1="0"
              y1="0"
              x2="0"
              y2="6"
              stroke="var(--text-muted)"
              strokeWidth="1.2"
              opacity="0.5"
            />
          </pattern>
        </defs>
        {props.title && (
          <text
            x={m.l}
            y={15}
            className="label"
            style={{ fontWeight: 600, fill: "var(--text)" }}
          >
            {props.title}
          </text>
        )}
        {rects.map((r, k) => (
          <rect
            key={k}
            x={x(r.a)}
            y={m.t}
            width={Math.max(0.5, x(r.b) - x(r.a))}
            height={H - m.t - m.b}
            fill={r.fill}
            opacity={r.op}
          />
        ))}
        {yt.map((v) => (
          <g key={v}>
            <line
              className="grid"
              x1={m.l}
              x2={W - m.r}
              y1={y(v)}
              y2={y(v)}
              opacity={0.4}
            />
            <text className="tick" x={m.l - 6} y={y(v) + 4} textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <path d={d} fill="none" stroke="var(--text)" strokeWidth={1.3} />
        {peaks
          ?.filter((p) => p >= i0 && p < i1)
          .map((p) => (
            <circle
              key={p}
              cx={x(p)}
              cy={y(gfp[p])}
              r={2.4}
              fill="var(--accent)"
            />
          ))}
        <line
          className="axis"
          x1={m.l}
          x2={W - m.r}
          y1={H - m.b}
          y2={H - m.b}
        />
        {xt
          .filter((v) => v >= t0 && v <= t1)
          .map((v) => (
            <text
              key={v}
              className="tick"
              x={m.l + ((v - t0) / (t1 - t0)) * (W - m.l - m.r)}
              y={H - m.b + 15}
              textAnchor="middle"
            >
              {v}
            </text>
          ))}
        <text className="label" x={(W + m.l) / 2} y={H - 3} textAnchor="middle">
          Time (s)
        </text>
        <text
          className="label"
          x={12}
          y={(H - m.b + m.t) / 2}
          textAnchor="middle"
          transform={`rotate(-90 12 ${(H - m.b + m.t) / 2})`}
        >
          GFP (µV)
        </text>
      </svg>
    </div>
  );
}
