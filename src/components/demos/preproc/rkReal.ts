/**
 * Real-data part of the rank demo: the 30 scalp channels of ERP CORE participant 13 (the 'typical' raw
 * excerpt, 150 s at 256 Hz) under five preprocessing histories, and their singular values.
 *
 * ICA: the stored decomposition of the same participant (erpcore_ica.json: picard, average reference,
 * 29 components). Its matrices are stored to 5 decimals, which leaves the mixing columns summing to
 * ~1e−5 instead of 0; removing components with them would leave a residue in the removed directions and
 * hide the drop in rank. The columns are therefore re-centred and the oblique projector
 * P = A_d (W_d A_d)⁻¹ W_d is used, which differs from the stored A_d W_d by less than 0.0002 µV here.
 */
import type { Vec3 } from "../../../lib/dsp/sphereEEG";
import { numpyTol, rankOf, singularValues } from "../../../lib/dsp/rank";
import { interpolateBads } from "./bcReal";

export type RankCase = "recorded" | "p9p10" | "average" | "interp" | "ica";
export const RANK_CASES: RankCase[] = [
  "recorded",
  "p9p10",
  "average",
  "interp",
  "ica",
];
export const RANK_CASE_LABEL: Record<RankCase, string> = {
  recorded: "As recorded",
  p9p10: "P9/P10 reference",
  average: "Average reference",
  interp: "2 interpolated + average",
  ica: "Average + 3 ICs removed",
};
/** Channels treated as bad and interpolated (spherical splines) in the 'interp' case. */
export const RANK_INTERP = ["F7", "PO4"];
/** The three components ICLabel calls ‘eye’ in erpcore_ica.json. */
export const RANK_ICA_DROP = [0, 4, 13];

export interface IcaMatrices {
  channels: string[];
  mixing: number[][];
  unmixing: number[][];
  mean_uv: number[];
}

function average(x: Float64Array[]): Float64Array[] {
  const n = x[0].length;
  const m = new Float64Array(n);
  for (const c of x) for (let t = 0; t < n; t++) m[t] += c[t] / x.length;
  return x.map((c) => c.map((v, t) => v - m[t]));
}

/** Small dense solve (Gaussian elimination with partial pivoting), k × k. */
function solve(M: number[][], B: number[][]): number[][] {
  const k = M.length;
  const a = M.map((r, i) => [...r, ...B[i]]);
  const w = a[0].length;
  for (let c = 0; c < k; c++) {
    let p = c;
    for (let r = c + 1; r < k; r++)
      if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    [a[c], a[p]] = [a[p], a[c]];
    for (let r = 0; r < k; r++) {
      if (r === c) continue;
      const f = a[r][c] / a[c][c];
      for (let j = c; j < w; j++) a[r][j] -= f * a[c][j];
    }
  }
  return a.map((r, i) => r.slice(k).map((v) => v / a[i][i]));
}

/** Data with the given ICA components removed (see the module note). */
export function removeComponents(
  x: Float64Array[],
  ica: IcaMatrices,
  drop: number[],
): Float64Array[] {
  const m = x.length;
  const n = x[0].length;
  const Ad = Array.from({ length: m }, (_, c) =>
    drop.map((k) => ica.mixing[c][k]),
  );
  for (let j = 0; j < drop.length; j++) {
    let mu = 0;
    for (let c = 0; c < m; c++) mu += Ad[c][j];
    mu /= m;
    for (let c = 0; c < m; c++) Ad[c][j] -= mu;
  }
  const Wd = drop.map((k) => ica.unmixing[k]);
  const WA = Wd.map((w) =>
    drop.map((_, j) => w.reduce((acc, wc, c) => acc + wc * Ad[c][j], 0)),
  );
  const B = solve(WA, Wd); // (W_d A_d)⁻¹ W_d, k × m
  const out = x.map((c) => Float64Array.from(c));
  const src = new Float64Array(n);
  for (let j = 0; j < drop.length; j++) {
    src.fill(0);
    for (let c = 0; c < m; c++) {
      const b = B[j][c];
      const mu = ica.mean_uv[c];
      const xc = x[c];
      for (let t = 0; t < n; t++) src[t] += b * (xc[t] - mu);
    }
    for (let c = 0; c < m; c++) {
      const a = Ad[c][j];
      const oc = out[c];
      for (let t = 0; t < n; t++) oc[t] -= a * src[t];
    }
  }
  return out;
}

/** The 30 scalp channels after one preprocessing history. */
export function caseData(
  rc: RankCase,
  x: Float64Array[],
  names: string[],
  u: Vec3[],
  ica: IcaMatrices,
): Float64Array[] {
  if (rc === "recorded") return x;
  if (rc === "p9p10") {
    const a = x[names.indexOf("P9")];
    const b = x[names.indexOf("P10")];
    return x.map((c) => c.map((v, t) => v - 0.5 * (a[t] + b[t])));
  }
  if (rc === "average") return average(x);
  if (rc === "interp")
    return average(
      interpolateBads(
        x,
        u,
        names.map((n) => RANK_INTERP.includes(n)),
      ),
    );
  return removeComponents(average(x), ica, RANK_ICA_DROP);
}

export interface RankResult {
  s: Float64Array;
  tol: number;
  rank: number;
}

export function rankResult(y: Float64Array[]): RankResult {
  const s = singularValues(y);
  const tol = numpyTol(s, y.length, y[0].length);
  return { s, tol, rank: rankOf(s, tol) };
}
