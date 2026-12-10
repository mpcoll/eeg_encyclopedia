import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { applyT, fitMatched, NearestGrid, projectTop, type Similarity, type V3 } from '../digitization';
import { checkSim, fiducialSim, type DigHead, type EarDir, type FitMode, type Scenario } from '../digSim';
import { rng } from '../random';

const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/digitization_mne.json'), 'utf8'));
const head: DigHead = JSON.parse(readFileSync(resolve(__dirname, '../../../../public/data/src_dig_head.json'), 'utf8'));
const grid = new NearestGrid(head.scalp, 8);

const toMat = (T: Similarity) => [0, 1, 2].map((i) => [0, 1, 2].map((j) => T.s * T.R[i * 3 + j]).concat(T.t[i]));
function expectT(T: Similarity, M: number[][], digits = 6) {
  const A = toMat(T);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 4; j++) expect(A[i][j]).toBeCloseTo(M[i][j], digits);
}

describe('fitMatched = mne.transforms.fit_matched_points', () => {
  for (const c of fx.matched.cases) {
    it(`weights ${c.weights ? 'yes' : 'no'}, scale ${c.scale}`, () => {
      const T = fitMatched(fx.matched.src, fx.matched.tgt, { weights: c.weights ?? undefined, scale: c.scale });
      expectT(T, c.T, 6);
    });
  }
  it('recovers an exact similarity transform', () => {
    const src: V3[] = head.pos.slice(0, 10);
    const T0: Similarity = { R: Float64Array.from([0, -1, 0, 1, 0, 0, 0, 0, 1]), t: [5, -3, 2], s: 1.2 };
    const T = fitMatched(src, src.map((p) => applyT(T0, p)), { scale: true });
    expectT(T, toMat(T0), 9);
  });
});

describe('NearestGrid is exact', () => {
  it('matches brute force', () => {
    const r = rng(3);
    for (let n = 0; n < 200; n++) {
      const p: V3 = [(r() - 0.5) * 260, (r() - 0.5) * 260, (r() - 0.3) * 200];
      let best = Infinity;
      for (const q of head.scalp) best = Math.min(best, Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]));
      expect(grid.nearest(p).dist).toBeCloseTo(best, 12);
    }
  });
});

describe('fiducial simulation = the Python version', () => {
  for (const f of fx.fiducial) {
    it(`${f.d} mm ${f.dir} ${f.ears} ${f.fit} face ${f.face}`, () => {
      const res = fiducialSim(head, grid, { d: f.d, dir: f.dir as EarDir, ears: f.ears, fit: f.fit as FitMode, face: f.face, hspNoise: 1, seed: 1 });
      expectT(res.T, f.T, 5);
      res.errors.forEach((e, i) => expect(e).toBeCloseTo(f.errors[i], 4));
      if (Math.max(...res.errors) - Math.min(...res.errors) > 0.01) expect(head.names[res.worst]).toBe(f.worst); // a pure translation has no worst
    });
  }
});

describe('checking a digitization = the Python version', () => {
  for (const c of fx.check) {
    it(c.scenario, () => {
      const res = checkSim(head, grid, { scenario: c.scenario as Scenario, threshold: c.threshold, seed: 2 });
      expectT(res.T, c.T, 5);
      const labelled = res.residual.filter((v) => v !== null) as number[];
      labelled.forEach((v, i) => expect(v).toBeCloseTo(c.residual[i], 4));
      expect(res.flagged.map((f) => head.names[f.index]).sort()).toEqual(c.flagged);
      expect(res.duplicates.length).toBe(c.duplicates.length);
      expect(res.nInliers).toBe(c.n_inliers);
    });
  }
});

describe('projectTop', () => {
  it('puts the vertex at the centre and the equator at 0.75', () => {
    expect(projectTop([0, 0, 50], [0, 0, 0])).toEqual([0, 0]);
    const [x, y] = projectTop([0, 80, 0], [0, 0, 0]);
    expect(x).toBeCloseTo(0, 12);
    expect(y).toBeCloseTo(0.75, 12);
  });
});
