import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  EPS,
  numpyTol,
  rankOf,
  simulateCloud,
  singularValues,
  type CloudKind,
} from "../rank";
import { decodeRaw, type ErpcoreRawMeta } from "../../data/erpcoreRaw";
import {
  caseData,
  rankResult,
  RANK_CASES,
  type IcaMatrices,
  type RankCase,
} from "../../../components/demos/preproc/rkReal";
import type { Vec3 } from "../sphereEEG";

const root = resolve(__dirname, "../../../..");

describe("singular values at machine precision", () => {
  it("matches known singular values and finds an exact dependency", () => {
    // rows: a, b, a + b → rank 2
    const a = Float64Array.from(
      { length: 200 },
      (_, t) => Math.sin(t / 7) + 0.1 * Math.cos(t * 1.3),
    );
    const b = Float64Array.from({ length: 200 }, (_, t) => Math.cos(t / 3));
    const c = a.map((v, t) => v + b[t]);
    const s = singularValues([a, b, c]);
    expect(rankOf(s, numpyTol(s, 3, 200))).toBe(2);
    expect(s[2] / s[0]).toBeLessThan(1e-14);
    // diagonal scaling of orthogonal rows: singular values are the row norms
    const e = [0, 1, 2].map((k) =>
      Float64Array.from(
        { length: 64 },
        (_, t) => Math.cos((2 * Math.PI * (k + 1) * t) / 64) * (k + 1),
      ),
    );
    const s2 = singularValues(e, false);
    expect(Array.from(s2).map((v) => v / Math.sqrt(32))).toEqual(
      [3, 2, 1].map((v) => expect.closeTo(v, 10)),
    );
    expect(EPS).toBe(Number.EPSILON);
  });
});

describe("three simulated channels", () => {
  const want: Record<CloudKind, number> = {
    independent: 3,
    average: 2,
    interpolated: 2,
    bridged: 3,
    ica: 2,
  };
  for (const k of Object.keys(want) as CloudKind[])
    it(`${k}: rank ${want[k]}`, () => {
      const { s, dirs } = simulateCloud(k);
      expect(rankOf(s, numpyTol(s, 3, 400))).toBe(want[k]);
      if (want[k] === 2) expect(s[2] / s[0]).toBeLessThan(1e-14);
      if (k === "average")
        expect(
          Math.abs(dirs[2][0] + dirs[2][1] + dirs[2][2]) / Math.sqrt(3),
        ).toBeCloseTo(1, 10);
      if (k === "bridged") {
        expect(s[2] / s[0]).toBeGreaterThan(1e-3);
        expect(s[2] / s[0]).toBeLessThan(0.05);
      }
    });
});

describe("ERP CORE participant 13: rank after each preprocessing step", () => {
  const meta = JSON.parse(
    readFileSync(resolve(root, "public/data/erpcore_raw_typical.json"), "utf8"),
  ) as ErpcoreRawMeta;
  const b = readFileSync(resolve(root, "public/data/erpcore_raw_typical.bin"));
  const raw = decodeRaw(
    meta,
    new Int16Array(b.buffer, b.byteOffset, b.byteLength / 2),
  );
  const ica = JSON.parse(
    readFileSync(resolve(root, "public/data/erpcore_ica.json"), "utf8"),
  ) as IcaMatrices;
  const names = meta.channels.slice(0, 30);
  const x = raw.data.slice(0, 30);
  const u = meta.u as Vec3[];
  // numpy.linalg.matrix_rank on the same data (data/scripts check, MNE 1.13): 30, 29, 29, 27, 26
  const want: Record<RankCase, number> = {
    recorded: 30,
    p9p10: 29,
    average: 29,
    interp: 27,
    ica: 26,
  };
  it("matches numpy for every case", () => {
    expect(ica.channels).toEqual(names);
    for (const rc of RANK_CASES) {
      const r = rankResult(caseData(rc, x, names, u, ica));
      expect(r.rank, rc).toBe(want[rc]);
      // a clear cliff: the dropped singular values are at rounding level, the kept ones far above
      if (r.rank < 30) {
        expect(r.s[r.rank] / r.s[0]).toBeLessThan(1e-13);
        expect(r.s[r.rank - 1] / r.s[0]).toBeGreaterThan(1e-4);
      }
    }
  }, 30000);
});
