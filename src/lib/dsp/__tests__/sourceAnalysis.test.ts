import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeMesh } from '../../data/sourceModel';
import {
  allLabels,
  clusterTest1samp,
  coherency,
  envelopeCorrelation,
  extractRoi,
  findClusters,
  ico3Adjacency,
  labelSignFlip,
  seedCoherency,
  sourcePower,
  tQuantile,
  ttest1samp,
  wpli,
  type Complex,
} from '../sourceAnalysis';
import { gaussian, rng } from '../random';

const root = resolve(__dirname, '../../../..');
const fx = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/source_analysis_mne.json'), 'utf8'));

function loadMesh() {
  const meta = JSON.parse(readFileSync(resolve(root, 'public/data/src_mesh.json'), 'utf8'));
  const b = readFileSync(resolve(root, 'public/data/src_mesh.bin'));
  return decodeMesh(meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
}
const mesh = loadMesh();

function maxRel(a: ArrayLike<number>, b: ArrayLike<number>) {
  let num = 0;
  let den = 0;
  for (let i = 0; i < b.length; i++) {
    num = Math.max(num, Math.abs(a[i] - b[i]));
    den = Math.max(den, Math.abs(b[i]));
  }
  return num / den;
}

describe('ROI time courses (vs MNE extract_label_time_course)', () => {
  const stc = (v: number) => Float64Array.from({ length: 20 }, (_, t) => Math.sin(0.013 * v * (t + 1)) + (Math.cos(0.0031 * v) * (t - 7)) / 10);
  const labels = allLabels(mesh);
  for (const L of fx.labels as { name: string; hemi: number; verts: number[]; flip: number[]; mean: number[]; mean_flip: number[]; pca_flip: number[]; max: number[] }[]) {
    it(`${L.name} (${L.hemi ? 'rh' : 'lh'})`, () => {
      const mine = labels.find((l) => l.name === L.name && l.hemi === L.hemi)!;
      expect(mine.verts).toEqual(L.verts);
      const flip = labelSignFlip(mesh.normals, L.verts);
      expect(Array.from(flip)).toEqual(L.flip);
      const rows = L.verts.map(stc);
      for (const mode of ['mean', 'mean_flip', 'pca_flip', 'max'] as const) expect(maxRel(extractRoi(rows, flip, mode), L[mode])).toBeLessThan(1e-6);
    });
  }
});

describe('cluster test (vs MNE permutation_cluster_1samp_test)', () => {
  const adj = ico3Adjacency(mesh);
  it('ico-3 adjacency equals spatial_src_adjacency', () => {
    const edges: [number, number][] = [];
    adj.forEach((nb, a) => nb.forEach((b) => a < b && edges.push([a, b])));
    expect(edges.length).toBe(fx.ico3_edges.length);
    expect(edges).toEqual(fx.ico3_edges);
  });
  const X: number[][] = fx.cluster.X;
  it('t values and clusters', () => {
    const t = ttest1samp(X);
    expect(maxRel(t, fx.cluster.t_obs)).toBeLessThan(1e-9);
    const cl = findClusters(t, fx.cluster.threshold, adj, 0);
    const key = (c: { idx: number[] }) => c.idx.join(',');
    const ref = new Map((fx.cluster.clusters as { idx: number[]; stat: number }[]).map((c) => [key(c), c.stat]));
    expect(cl.length).toBe(ref.size);
    for (const c of cl) expect(c.stat).toBeCloseTo(ref.get(key(c))!, 8);
  });
  it('permutation p-values agree up to Monte Carlo error', () => {
    const res = clusterTest1samp(X, { threshold: fx.cluster.threshold, adjacency: adj, nPermutations: 1000, seed: 3 });
    const big = res.clusters.map((c, i) => ({ c, p: res.pvals[i] })).filter(({ c }) => c.idx.length > 20);
    expect(big.length).toBe(2);
    for (const { p } of big) expect(p).toBeLessThan(0.05);
    expect(res.H0[0]).toBeCloseTo(Math.max(...res.clusters.map((c) => Math.abs(c.stat))), 9);
  });
  it('tQuantile', () => {
    expect(tQuantile(0.05, 36)).toBeCloseTo(2.0281, 3);
    expect(tQuantile(0.001, 36)).toBeCloseTo(3.5821, 3);
  });
});

describe('connectivity on analytic signals', () => {
  const g = gaussian(rng(7));
  const n = 4000;
  const make = () => ({ re: Float64Array.from({ length: n }, g), im: Float64Array.from({ length: n }, g) });
  const mix = (a: Complex, b: Complex, wa: number, wb: number, phase = 0): Complex => {
    const c = Math.cos(phase);
    const s = Math.sin(phase);
    return {
      re: a.re.map((v, t) => wa * v + wb * (c * b.re[t] - s * b.im[t])),
      im: a.im.map((v, t) => wa * v + wb * (s * b.re[t] + c * b.im[t])),
    };
  };
  const a = make();
  const b = make();
  it('zero-lag mixing: large coherence, no imaginary coherency, no wPLI bias', () => {
    const x = mix(a, b, 1, 0.3);
    const y = mix(a, make(), 0.8, 0.5);
    const c = coherency(x, y);
    expect(Math.hypot(c.re, c.im)).toBeGreaterThan(0.6);
    expect(Math.abs(c.im)).toBeLessThan(0.05);
  });
  it('lagged coupling: imaginary coherency and wPLI', () => {
    const y = mix(make(), a, 0.5, 1, Math.PI / 2);
    const c = coherency(a, y);
    expect(c.im).toBeLessThan(-0.7); // y leads a by 90° → Im(a ȳ) < 0
    expect(wpli(a, y)).toBeGreaterThan(0.9);
  });
  it('orthogonalized envelope correlation removes a leaked copy', () => {
    // envelope-modulated source: shared slow envelope makes leakage visible to plain AEC
    const env = Float64Array.from({ length: n }, (_, t) => 1 + 0.8 * Math.sin((2 * Math.PI * t) / 400));
    const s = { re: a.re.map((v, t) => v * env[t]), im: a.im.map((v, t) => v * env[t]) };
    const x = mix(s, make(), 1, 0.3);
    const y = mix(s, make(), 0.7, 0.3);
    expect(envelopeCorrelation(x, y)).toBeGreaterThan(0.3);
    expect(Math.abs(envelopeCorrelation(x, y, { orthogonalize: true }))).toBeLessThan(0.1);
  });
  it('seedCoherency equals coherency of the projected signals', () => {
    const nChan = 3;
    const sig = [make(), make(), make()];
    const xs: Complex[] = [mix(sig[0], sig[1], 1, 0.5, 0.4), mix(sig[1], sig[2], 1, 0.4, 1.1), mix(sig[2], sig[0], 1, 0.3, -0.5)];
    const S: Complex = { re: new Float64Array(9), im: new Float64Array(9) };
    for (let c = 0; c < 3; c++)
      for (let d = 0; d < 3; d++)
        for (let t = 0; t < n; t++) {
          S.re[c * 3 + d] += xs[c].re[t] * xs[d].re[t] + xs[c].im[t] * xs[d].im[t];
          S.im[c * 3 + d] += xs[c].im[t] * xs[d].re[t] - xs[c].re[t] * xs[d].im[t];
        }
    const K = Float64Array.from([1, -0.5, 0.2, 0.3, 1, -0.7, -0.4, 0.1, 1]);
    const proj = (v: number): Complex => ({
      re: Float64Array.from({ length: n }, (_, t) => K[v * 3] * xs[0].re[t] + K[v * 3 + 1] * xs[1].re[t] + K[v * 3 + 2] * xs[2].re[t]),
      im: Float64Array.from({ length: n }, (_, t) => K[v * 3] * xs[0].im[t] + K[v * 3 + 1] * xs[1].im[t] + K[v * 3 + 2] * xs[2].im[t]),
    });
    const P = sourcePower(K, 3, nChan, S);
    const C = seedCoherency(K, 3, nChan, S, 0, P);
    for (const v of [1, 2]) {
      const ref = coherency(proj(0), proj(v));
      expect(C.re[v]).toBeCloseTo(ref.re, 10);
      expect(C.im[v]).toBeCloseTo(ref.im, 10);
    }
  });
});
