import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeLeadfield, decodeMesh, pickMontage, vertexNeighbors } from '../../data/sourceModel';
import { makeLcmv, makeMinNorm } from '../inverse';
import { mxne } from '../sparse';
import * as IC from '../inverseCompare';

const root = resolve(__dirname, '../../../..');
function pair(name: string) {
  const meta = JSON.parse(readFileSync(resolve(root, `public/data/${name}.json`), 'utf8'));
  const b = readFileSync(resolve(root, `public/data/${name}.bin`));
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}

const mesh = decodeMesh(...pair('src_mesh'));
const lf0 = decodeLeadfield(...pair('src_lf_fixed'));
const all = pickMontage(lf0, 'all');
const lf = pickMontage(lf0, '64');
const gain = { G: lf.G, nChan: lf.nChan, nSrc: lf.nSrc };
const Cn = IC.brainNoiseCov(lf);
const ex = IC.exampleVertices(mesh, all);
const test = [ex.occipital, ex.central, ex.insula, ex.medial, 100, 3000, 4500];

describe('resolution functions', { timeout: 120000 }, () => {
  it('noise normalization leaves CTF shapes unchanged (Hauk et al., 2011)', () => {
    const mne = makeMinNorm(gain, Cn, 'MNE');
    for (const method of ['dSPM', 'sLORETA'] as const) {
      const inv = makeMinNorm(gain, Cn, method);
      for (const j of test) {
        const r = IC.absCorrelation(IC.resolutionFunction(inv, gain, j, 'ctf'), IC.resolutionFunction(mne, gain, j, 'ctf'));
        expect(r).toBeGreaterThan(0.999999);
      }
    }
  });

  it('sLORETA and eLORETA PSFs peak at the source', () => {
    for (const method of ['sLORETA', 'eLORETA'] as const) {
      const inv = makeMinNorm(gain, Cn, method);
      for (const j of test) expect(IC.functionMetrics(IC.resolutionFunction(inv, gain, j, 'psf'), j, mesh.pos).ple).toBe(0);
    }
  });

  it('plain MNE pulls the deep insula source toward the surface', () => {
    const inv = makeMinNorm(gain, Cn, 'MNE', { depth: null });
    expect(IC.functionMetrics(IC.resolutionFunction(inv, gain, ex.insula, 'psf'), ex.insula, mesh.pos).ple).toBeGreaterThan(0.02);
  });

  it('resolutionMaps agrees with functionMetrics source by source', () => {
    const inv = makeMinNorm(gain, Cn, 'dSPM');
    const r = IC.resolutionMaps(inv, gain, mesh.pos, test, 'psf');
    const oa = test.map((j) => IC.functionMetrics(IC.resolutionFunction(inv, gain, j, 'psf'), j, mesh.pos).oa);
    const oaMax = Math.max(...oa);
    test.forEach((j, k) => {
      const m = IC.functionMetrics(IC.resolutionFunction(inv, gain, j, 'psf'), j, mesh.pos);
      expect(r.ple[k]).toBeCloseTo(m.ple, 12);
      expect(r.sd[k]).toBeCloseTo(m.sd, 12);
      expect(r.oa[k]).toBeCloseTo(m.oa / oaMax, 12);
    });
  });

  it('a PSF that is a delta at the source has zero error and zero dispersion', () => {
    const f = new Float64Array(mesh.nVertices);
    f[ex.central] = 2;
    const m = IC.functionMetrics(f, ex.central, mesh.pos);
    expect(m.ple).toBe(0);
    expect(m.sd).toBe(0);
    expect(m.relAmp).toBe(1);
  });
});

describe('map scores', { timeout: 120000 }, () => {
  const areas = IC.vertexAreas(mesh);
  const nb = vertexNeighbors(mesh);
  const bump = (c: number, width: number) =>
    Float64Array.from({ length: mesh.nVertices }, (_, i) => {
      const d = Math.hypot(mesh.pos[3 * i] - mesh.pos[3 * c], mesh.pos[3 * i + 1] - mesh.pos[3 * c + 1], mesh.pos[3 * i + 2] - mesh.pos[3 * c + 2]);
      return Math.exp(-(d * d) / (2 * width * width));
    });

  it('vertex areas add up to the surface area', () => {
    const total = areas.reduce((a, b) => a + b, 0);
    expect(total).toBeGreaterThan(0.1); // m², about 1222 cm² for this template surface
    expect(total).toBeLessThan(0.15);
  });

  it('scores a bump on the source as found, with zero error', () => {
    const s = IC.scoreMap(bump(ex.central, 0.01), mesh, [[ex.central]], areas, nb);
    expect(s.peakError).toBe(0);
    expect(s.found).toEqual([true]);
    expect(s.areaNearTruth).toBeGreaterThan(0.95);
  });

  it('a bump 5 cm away is not found, and a flat map finds nothing', () => {
    const far = IC.verticesWithin(mesh, ex.central, 0.06).find((v) => {
      const d = Math.hypot(mesh.pos[3 * v] - mesh.pos[3 * ex.central], mesh.pos[3 * v + 1] - mesh.pos[3 * ex.central + 1], mesh.pos[3 * v + 2] - mesh.pos[3 * ex.central + 2]);
      return d > 0.05 && mesh.hemi[v] === mesh.hemi[ex.central];
    })!;
    const s = IC.scoreMap(bump(far, 0.01), mesh, [[ex.central]], areas, nb);
    expect(s.peakError).toBeGreaterThan(0.05);
    expect(s.found).toEqual([false]);
    expect(IC.scoreMap(new Float64Array(mesh.nVertices).fill(1), mesh, [[ex.central]], areas, nb).found).toEqual([false]);
    expect(Number.isNaN(IC.scoreMap(new Float64Array(mesh.nVertices), mesh, [[ex.central]], areas, nb).peakError)).toBe(true);
  });
});

describe('simulation helpers', { timeout: 120000 }, () => {
  const scs = IC.makeScenarios(mesh, all);

  it('scenarioSecondMoment scales the noise to the requested SNR (ratio of traces)', () => {
    const { S, signal, noiseScale } = IC.scenarioSecondMoment(lf, scs.focal, Cn, 3);
    const n = lf.nChan;
    let trS = 0;
    let trAll = 0;
    for (let a = 0; a < n; a++) {
      trS += signal[a * n + a];
      trAll += S[a * n + a];
    }
    expect(trS / (trAll - trS)).toBeCloseTo(9, 9);
    expect(noiseScale).toBeGreaterThan(0);
  });

  it('virtual samples reproduce the second moment', () => {
    const { S } = IC.scenarioSecondMoment(lf, scs.two, Cn, 3);
    const M = IC.virtualSamples(S, lf.nChan);
    const S2 = IC.secondMoment(M);
    let err = 0;
    let ref = 0;
    for (let i = 0; i < S.length; i++) {
      err = Math.max(err, Math.abs(S2[i] - S[i]));
      ref = Math.max(ref, Math.abs(S[i]));
    }
    expect(err / ref).toBeLessThan(1e-8);
  });

  it('simulated recordings have one row per channel and the arena length', () => {
    const X = IC.simulateScenario(lf, scs.focal, Cn, 1, 3);
    expect(X.length).toBe(lf.nChan);
    expect(X[0].length).toBe(IC.ARENA_NTIMES);
  });

  it('erpInverseInputs: window mean, and second moments divided by the number of participants', () => {
    const times = Float64Array.from({ length: 10 }, (_, t) => (t - 4) * 0.05); // −200 … 250 ms
    const diff = [0, 1, 2].map((s) => [0, 1].map((c) => Array.from(times, (t, k) => (c + 1) * (s + 1) * (t < 0 ? (k % 2 ? 1 : -1) : 2))));
    const r = IC.erpInverseInputs(diff, times, [100, 200], [-200, 0], [0, 250]);
    expect(r.xs[0].length).toBe(3); // 100, 150 and 200 ms
    expect(r.x[0]).toBeCloseTo(4, 12); // (1 + 2 + 3) × 2 / 3
    expect(r.x[1]).toBeCloseTo(8, 12);
    // baseline: values ±(c+1)(s+1) at −200…−50 ms and 2(c+1)(s+1) at 0 ms
    const m00 = ((1 + 4 + 9) * 4 + (1 + 4 + 9) * 4) / (5 * 3) / 3;
    expect(r.noiseCov[0]).toBeCloseTo(m00, 12);
    expect(r.nSubjects).toBe(3);
  });
});

describe('arena', { timeout: 120000 }, () => {
  it('LCMV loses correlated sources that MxNE and sLORETA find', () => {
    const scs = IC.makeScenarios(mesh, all);
    scs.correlated.rho = 0.98;
    const mn = {
      MNE: makeMinNorm(gain, Cn, 'MNE'),
      dSPM: makeMinNorm(gain, Cn, 'dSPM'),
      sLORETA: makeMinNorm(gain, Cn, 'sLORETA'),
      eLORETA: makeMinNorm(gain, Cn, 'eLORETA'),
    };
    const res = IC.runArena(lf, Cn, mn, scs.correlated, 3, 'exact', 1, mesh, IC.vertexAreas(mesh), vertexNeighbors(mesh), (g, Cd, C) => makeLcmv(g, Cd, C), (g, C, d) => mxne(g, C, d, { alpha: IC.ARENA_MXNE_ALPHA }));
    const by = Object.fromEntries(res.map((r) => [r.method, r.score]));
    expect(by.LCMV.found.filter(Boolean).length).toBe(0);
    expect(by.MxNE.found.filter(Boolean).length).toBe(2);
    expect(by.sLORETA.found.filter(Boolean).length).toBe(2);
    expect(by.sLORETA.peakError).toBe(0);
  }, 300000);
});
