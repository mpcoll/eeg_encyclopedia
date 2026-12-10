/**
 * Simulation for the sparse-method demo: focal or extended sources on the ico-3 source space, time
 * courses of 30 samples at 200 Hz, and noise drawn from a known covariance at a given SNR.
 */
import { geodesicDistances, type SourceMesh } from '../../../lib/data/sourceModel';
import type { GainMatrix } from '../../../lib/dsp/inverse';
import { gaussian, rng } from '../../../lib/dsp/random';

export const SB_T = 30;
export const SB_SFREQ = 200;
export const SB_TIMES_MS = Array.from({ length: SB_T }, (_, t) => (1000 * t) / SB_SFREQ);
export const PATCH_RADIUS = 0.025; // m, geodesic

export type Scenario = 'two' | 'patch';

/** Time courses (nA·m, before SNR scaling): an 8-Hz burst and a Gaussian bump peaking at 80 ms. */
export function timeCourses(): [Float64Array, Float64Array] {
  const a = new Float64Array(SB_T);
  const b = new Float64Array(SB_T);
  for (let t = 0; t < SB_T; t++) {
    const s = t / SB_SFREQ;
    a[t] = 30 * Math.sin(2 * Math.PI * 8 * s) * Math.sin((Math.PI * (t + 0.5)) / SB_T);
    b[t] = 25 * Math.exp(-(((s - 0.08) / 0.025) ** 2));
  }
  return [a, b];
}

export interface Truth {
  /** ico-3 indices (into the gain's sources) carrying signal, and their time courses. */
  sources: { idx: number; tc: Float64Array }[];
  /** The 'centre' sources (ico-3 indices) used for distance readouts. */
  centres: number[];
  /** ico-4 vertices of the patch (for an outline), if any. */
  patch4: number[];
}

/** Seeds are given as ico-4 vertices; the nearest ico-3 sources carry the signal. */
export function makeTruth(mesh: SourceMesh, scenario: Scenario, seeds4: [number, number]): Truth {
  const ico3 = Array.from(mesh.ico3);
  const toIco3 = (v4: number) => {
    // nearest ico-3 source in space
    let best = 0;
    let bd = Infinity;
    for (let k = 0; k < ico3.length; k++) {
      const v = ico3[k];
      const d = (mesh.pos[3 * v] - mesh.pos[3 * v4]) ** 2 + (mesh.pos[3 * v + 1] - mesh.pos[3 * v4 + 1]) ** 2 + (mesh.pos[3 * v + 2] - mesh.pos[3 * v4 + 2]) ** 2;
      if (d < bd) {
        bd = d;
        best = k;
      }
    }
    return best;
  };
  const [ta, tb] = timeCourses();
  if (scenario === 'two') {
    const i = toIco3(seeds4[0]);
    const j = toIco3(seeds4[1]);
    return { sources: [{ idx: i, tc: ta }, { idx: j, tc: tb }], centres: [i, j], patch4: [] };
  }
  // Extended patch around the first seed: every ico-3 source within PATCH_RADIUS (geodesic), the
  // bump time course, total moment 3 × that of one focal source, shared equally.
  const c = toIco3(seeds4[0]);
  const d = geodesicDistances(mesh, ico3[c], PATCH_RADIUS * 1.01);
  const members = ico3.map((v, k) => ({ v, k })).filter(({ v }) => d[v] <= PATCH_RADIUS);
  const patch4: number[] = [];
  for (let v = 0; v < mesh.nVertices; v++) if (d[v] <= PATCH_RADIUS) patch4.push(v);
  const share = 3 / members.length;
  return {
    sources: members.map(({ k }) => ({ idx: k, tc: tb.map((x) => x * share) })),
    centres: [c],
    patch4,
  };
}

/** Sensor data [c][t] (µV) = signal scaled to the SNR + noise drawn from noiseCov (seeded). */
export function simulate(gain: GainMatrix, truth: Truth, noiseCov: ArrayLike<number>, snr: number, seed = 7): { data: Float64Array[]; scale: number } {
  const { nChan: n, nSrc, G } = gain;
  const sig = Array.from({ length: n }, () => new Float64Array(SB_T));
  for (const s of truth.sources)
    for (let c = 0; c < n; c++) {
      const g = G[c * nSrc + s.idx];
      for (let t = 0; t < SB_T; t++) sig[c][t] += g * s.tc[t];
    }
  // noise = L z, L = chol(N + ridge)
  let tr = 0;
  for (let i = 0; i < n; i++) tr += noiseCov[i * n + i];
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = noiseCov[i * n + j] + (i === j ? 1e-10 * (tr / n) : 0);
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      L[i * n + j] = i === j ? Math.sqrt(Math.max(s, 0)) : s / (L[j * n + j] || 1);
    }
  const gauss = gaussian(rng(seed));
  const noise = Array.from({ length: n }, () => new Float64Array(SB_T));
  const z = new Float64Array(n);
  for (let t = 0; t < SB_T; t++) {
    for (let i = 0; i < n; i++) z[i] = gauss();
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let k = 0; k <= i; k++) s += L[i * n + k] * z[k];
      noise[i][t] = s;
    }
  }
  // SNR relative to the noise's expected RMS (from the covariance), so the noise draw stays fixed.
  let ps = 0;
  for (let c = 0; c < n; c++) for (let t = 0; t < SB_T; t++) ps += sig[c][t] ** 2;
  const sigRms = Math.sqrt(ps / (n * SB_T));
  const noiseRms = Math.sqrt(tr / n);
  const scale = (snr * noiseRms) / sigRms;
  const data = sig.map((row, c) => row.map((v, t) => v * scale + noise[c][t]));
  return { data, scale };
}
