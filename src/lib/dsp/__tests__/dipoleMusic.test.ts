import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeVolume, interpColumns, gridColumns, pickVolumeMontage, mirrorPoint } from '../../data/sourceVolume';
import { decodeLeadfield, pickMontage } from '../../data/sourceModel';
import { dist, fitAt, fitMulti, fitSingle, lstsq, nelderMead, toMatrix } from '../dipoleFit';
import { prepareMusic, rapMusic, subspaceCorr } from '../music';

const root = resolve(__dirname, '../../../..');
function readPair(name: string) {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const b = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}
const vol = decodeVolume(...readPair('src_vol_lf'));
const dfx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/dipole_fit.json'), 'utf8'));
const rfx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/rap_music.json'), 'utf8'));

describe('lstsq', () => {
  it('solves an overdetermined system and reports the residual', () => {
    // y = 2 x0 − x1 + noise-free, plus one inconsistent row
    const A = [1, 0, 0, 1, 1, 1, 2, 1];
    const Y = [2, -1, 1, 4];
    const { X, rss } = lstsq(A, 4, 2, Y, 1);
    // normal equations solution
    expect(X[0]).toBeCloseTo(7 / 3, 9);
    expect(X[1]).toBeCloseTo(-1, 9);
    expect(rss).toBeCloseTo(1 / 3, 9);
  });
  it('handles collinear columns', () => {
    const A = [1, 2, 2, 4, 3, 6];
    const { rank, rss } = lstsq(A, 3, 2, [1, 2, 3], 1);
    expect(rank).toBe(1);
    expect(rss).toBeLessThan(1e-20);
  });
});

describe('nelderMead', () => {
  it('finds the minimum of the Rosenbrock function', () => {
    const f = (x: Float64Array) => (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2;
    const r = nelderMead(f, [-1.2, 1], { step: 0.5, maxIter: 2000, tolX: 1e-9, tolF: 1e-14 });
    expect(r.x[0]).toBeCloseTo(1, 3);
    expect(r.x[1]).toBeCloseTo(1, 3);
  });
});

describe('volume grid', () => {
  it('decodes 1821 points and interpolates exactly at grid points', () => {
    expect(vol.nPts).toBe(1821);
    const p = 900;
    const at = interpColumns(vol, [vol.pos[3 * p], vol.pos[3 * p + 1], vol.pos[3 * p + 2]])!;
    const g = gridColumns(vol, p);
    for (let i = 0; i < g.length; i++) expect(at[i]).toBeCloseTo(g[i], 7);
    expect(interpColumns(vol, [0.5, 0, 0])).toBeNull();
  });
  it('mirrors points across the midline', () => {
    for (const p of [100, 800, 1500]) {
      const q = mirrorPoint(vol, p);
      if (q < 0) continue;
      expect(vol.pos[3 * q]).toBeCloseTo(-vol.pos[3 * p], 6);
      expect(vol.pos[3 * q + 2]).toBeCloseTo(vol.pos[3 * p + 2], 6);
    }
  });
});

describe('dipole fit vs numpy and MNE (ERP CORE MMN)', () => {
  const v = pickVolumeMontage(vol, dfx.channels);
  const { Y, nT } = toMatrix(dfx.map as number[]);
  it('grid scan matches numpy', () => {
    const f = fitSingle(v, Y, nT, { refine: false });
    expect(f.best).toBe(dfx.scan_best);
    expect(f.gof).toBeCloseTo(dfx.scan_best_gof, 6);
    for (const [j, g] of Object.entries(dfx.scan_gof_sample as Record<string, number>)) expect(f.scan[Number(j)]).toBeCloseTo(g, 6);
    for (let k = 0; k < 3; k++) expect(f.moments[0][k]).toBeCloseTo(dfx.scan_best_moment[k], 4);
  });
  it('continuous refinement lands near MNE fit_dipole (BEM)', () => {
    const f = fitSingle(v, Y, nT);
    // MNE computes the BEM field at every simplex step; the browser interpolates a 10 mm grid.
    expect(dist(f.pos[0], dfx.mne_pos)).toBeLessThan(0.005);
    expect(Math.abs(f.gof - dfx.mne_gof)).toBeLessThan(0.003);
    expect(f.gof).toBeGreaterThanOrEqual(dfx.scan_best_gof);
  });
  it('two dipoles fit at least as well as one', () => {
    const one = fitSingle(v, Y, nT, { refine: false });
    const two = fitMulti(v, Y, nT, 2, { refine: false });
    expect(two.gof).toBeGreaterThanOrEqual(one.gof);
    const again = fitAt(two.grid.map((p) => gridColumns(v, p)), Y, v.nChan, nT);
    expect(again.gof).toBeCloseTo(two.gof, 10);
  });
});

describe('RAP-MUSIC and TRAP-MUSIC vs MNE', () => {
  const free = decodeLeadfield(...readPair('src_lf_free'));
  const lf = pickMontage(free, rfx.channels);
  const { Y, nT } = toMatrix(rfx.data as number[][]);
  const prep = prepareMusic({ G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc }, Y, nT);
  for (const kind of ['rap', 'trap'] as const) {
    it(`${kind}-music finds MNE's sources, orientations and GOF`, () => {
      const res = rapMusic(prep, 3, { trap: kind === 'trap' });
      const ref = rfx[kind].dipoles as { source: number; ori: number[] }[];
      const gofT = rfx[kind].gof_t as number[];
      expect(res.steps.map((s) => s.source)).toEqual(ref.map((r) => r.source));
      res.steps.forEach((s, i) => {
        const dot = Math.abs(s.ori[0] * ref[i].ori[0] + s.ori[1] * ref[i].ori[1] + s.ori[2] * ref[i].ori[2]);
        expect(dot).toBeGreaterThan(0.9999);
      });
      gofT.forEach((g, t) => expect(res.gofTimes[t]).toBeCloseTo(g, 4));
    });
  }
  it('subspace correlation is 1 for a topography inside the subspace', () => {
    const m = 4;
    const Gk = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
    const phi = new Float64Array([1, 0, 0, 0]);
    expect(subspaceCorr(Gk, m, phi, 1).corr).toBeCloseTo(1, 6);
  });
});
