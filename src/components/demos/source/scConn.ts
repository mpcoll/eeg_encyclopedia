/**
 * Simulation model of the source-connectivity demos (React-free, shared with the tests).
 *
 * Narrow-band activity is simulated directly as analytic (complex baseband) signals: a source is
 * z(t) = a(t)·e^{iφ(t)}, and the scalp analytic signal is the leadfield times the source signals
 * plus sensor noise. Everything downstream (coherency, wPLI, envelopes) works on these complex
 * signals, exactly as it would on the Hilbert or wavelet transform of real band-passed data.
 */
import type { Leadfield, SourceMesh } from '../../../lib/data/sourceModel';
import { gaussian, rng } from '../../../lib/dsp/random';
import { allLabels, type Complex } from '../../../lib/dsp/sourceAnalysis';
import { oscillator } from './saShared';
import { labelCentre } from './REModes';

export interface ConnSites {
  /** Seed region: left postcentral gyrus (somatosensory), as Hipp et al.'s example seed. */
  A: number;
  /** Its partner: right postcentral gyrus. */
  B: number;
  /** A strong, unconnected rhythm: right lateral occipital cortex. */
  C: number;
  /** A vertex about 2 cm from A (field-spread neighbour). */
  An: number;
  /** A vertex about 2 cm from B. */
  Bn: number;
  /** Background sources (ico-4 indices). */
  bg: number[];
}

function nearestAt(mesh: SourceMesh, from: number, dist: number, hemi: number): number {
  let best = from;
  let bd = Infinity;
  for (let v = 0; v < mesh.nVertices; v++) {
    if (mesh.hemi[v] !== hemi) continue;
    const d = Math.hypot(mesh.pos[3 * v] - mesh.pos[3 * from], mesh.pos[3 * v + 1] - mesh.pos[3 * from + 1], mesh.pos[3 * v + 2] - mesh.pos[3 * from + 2]);
    const err = Math.abs(d - dist) - 0.002 * mesh.sulc[v]; // prefer gyral crowns (negative sulc)
    if (err < bd) {
      bd = err;
      best = v;
    }
  }
  return best;
}

let sitesCache: ConnSites | null = null;
export function connSites(mesh: SourceMesh): ConnSites {
  if (sitesCache) return sitesCache;
  const labels = allLabels(mesh);
  const centre = (name: string, hemi: 0 | 1) => labelCentre(mesh, labels.find((l) => l.name === name && l.hemi === hemi)!.verts);
  const A = centre('postcentral', 0);
  const B = centre('postcentral', 1);
  const C = centre('lateraloccipital', 1);
  const r = rng(11);
  const bg: number[] = [];
  const ico3 = Array.from(mesh.ico3);
  while (bg.length < 300) {
    const v = ico3[Math.floor(r() * ico3.length)];
    if (!bg.includes(v) && v !== A && v !== B && v !== C) bg.push(v);
  }
  sitesCache = { A, B, C, An: nearestAt(mesh, A, 0.02, 0), Bn: nearestAt(mesh, B, 0.02, 1), bg };
  return sitesCache;
}

export interface ConnConfig {
  /** Phase coupling between A and B (0..1): the share of B's signal that is A's, lagged. */
  coupling: number;
  /** Phase lag of B behind A (degrees). */
  lagDeg: number;
  /** Source amplitudes (RMS, nA·m). */
  ampA: number;
  ampB: number;
  ampC: number;
  ampBg: number;
  /** Sensor noise RMS (µV). */
  noise: number;
}

export const CONN_DEFAULT: ConnConfig = { coupling: 0.6, lagDeg: 90, ampA: 20, ampB: 20, ampC: 40, ampBg: 6, noise: 0.5 };

function col(lf: Leadfield, v: number): Float64Array {
  const g = new Float64Array(lf.nChan);
  for (let c = 0; c < lf.nChan; c++) g[c] = lf.G[c * lf.nSrc + v];
  return g;
}

/**
 * Exact sensor cross-spectral matrix (µV², Hermitian) of the model, for unit-variance analytic
 * source signals scaled by their amplitudes: S = Σ σ_i² g_i g_iᵀ + coupling terms + noise.
 * With z_B = σ_B (c e^{−iθ} ẑ_A + √(1−c²) ŵ), E[z_A z̄_B] = c σ_A σ_B e^{iθ}: B lags A by θ.
 */
export function exactCsd(lf: Leadfield, sites: ConnSites, cfg: ConnConfig, withB = true): Complex {
  const n = lf.nChan;
  const re = new Float64Array(n * n);
  const im = new Float64Array(n * n);
  const addReal = (g: Float64Array, s2: number) => {
    for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) re[a * n + b] += s2 * g[a] * g[b];
  };
  const gA = col(lf, sites.A);
  const gB = col(lf, sites.B);
  addReal(gA, cfg.ampA ** 2);
  if (withB) addReal(gB, cfg.ampB ** 2);
  addReal(col(lf, sites.C), cfg.ampC ** 2);
  for (const v of sites.bg) addReal(col(lf, v), cfg.ampBg ** 2);
  if (withB && cfg.coupling > 0) {
    const th = (cfg.lagDeg * Math.PI) / 180;
    const k = cfg.coupling * cfg.ampA * cfg.ampB;
    for (let a = 0; a < n; a++)
      for (let b = 0; b < n; b++) {
        // E[x_a x̄_b] gets gA_a gB_b E[z_A z̄_B] + gB_a gA_b E[z_B z̄_A]
        re[a * n + b] += k * Math.cos(th) * (gA[a] * gB[b] + gB[a] * gA[b]);
        im[a * n + b] += k * Math.sin(th) * (gA[a] * gB[b] - gB[a] * gA[b]);
      }
  }
  // Sensor noise, average-referenced: σ² (I − 11ᵀ/n)
  const s2 = cfg.noise ** 2;
  for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) re[a * n + b] += s2 * ((a === b ? 1 : 0) - 1 / n);
  return { re, im };
}

/** Unit-RMS version of a complex signal. */
function unitRms(z: Complex): Complex {
  let p = 0;
  for (let t = 0; t < z.re.length; t++) p += z.re[t] ** 2 + z.im[t] ** 2;
  const f = 1 / Math.sqrt(p / z.re.length);
  return { re: z.re.map((v) => v * f), im: z.im.map((v) => v * f) };
}

export interface SimOptions {
  nTimes: number;
  seed: number;
  /** Envelope coupling of A and B through a shared slow envelope, with independent phases
   * (Hipp et al.'s case) instead of phase coupling. */
  envelopeOnly?: boolean;
  /** Strength of the shared slow envelope (log-amplitude SD) in envelope-only mode. */
  sharedEnv?: number;
}

interface BaseSim {
  key: string;
  /** Scalp analytic signals of everything except B (µV), average-referenced. */
  sensors: Complex[];
  zA: Complex;
  /** B's own (uncoupled) signal, or its full signal in envelope-only mode. */
  w: Complex;
}
let baseCache: BaseSim | null = null;

function baseSim(lf: Leadfield, sites: ConnSites, cfg: ConnConfig, opts: SimOptions): BaseSim {
  const key = [lf.channels.length, opts.nTimes, opts.seed, opts.envelopeOnly ? 1 : 0, opts.sharedEnv ?? 0, cfg.ampA, cfg.ampC, cfg.ampBg, cfg.noise].join('|');
  if (baseCache?.key === key) return baseCache;
  const T = opts.nTimes;
  const base = opts.seed * 1000;
  let zA: Complex;
  let w: Complex;
  if (opts.envelopeOnly) {
    const shared = oscillator(T, base + 1, { phaseStep: 0, envTau: 60, envSd: opts.sharedEnv ?? 0.6 });
    const amp = Float64Array.from(shared.re, (v, t) => Math.hypot(v, shared.im[t]));
    const uA = oscillator(T, base + 2, { envSd: 0.4 });
    const uB = oscillator(T, base + 3, { envSd: 0.4 });
    zA = unitRms({ re: uA.re.map((v, t) => v * amp[t]), im: uA.im.map((v, t) => v * amp[t]) });
    w = unitRms({ re: uB.re.map((v, t) => v * amp[t]), im: uB.im.map((v, t) => v * amp[t]) });
  } else {
    zA = unitRms(oscillator(T, base + 2));
    w = unitRms(oscillator(T, base + 3));
  }
  const n = lf.nChan;
  const sensors: Complex[] = Array.from({ length: n }, () => ({ re: new Float64Array(T), im: new Float64Array(T) }));
  addSource(sensors, col(lf, sites.A), zA, cfg.ampA);
  addSource(sensors, col(lf, sites.C), unitRms(oscillator(T, base + 4)), cfg.ampC);
  sites.bg.forEach((v, k) => addSource(sensors, col(lf, v), unitRms(oscillator(T, base + 10 + k)), cfg.ampBg));
  // Complex white sensor noise (variance noise² per channel), then the average reference
  const g = gaussian(rng(base + 7));
  const s = cfg.noise / Math.SQRT2;
  for (let t = 0; t < T; t++) {
    let mr = 0;
    let mi = 0;
    for (let c = 0; c < n; c++) {
      sensors[c].re[t] += s * g();
      sensors[c].im[t] += s * g();
      mr += sensors[c].re[t];
      mi += sensors[c].im[t];
    }
    mr /= n;
    mi /= n;
    for (let c = 0; c < n; c++) {
      sensors[c].re[t] -= mr;
      sensors[c].im[t] -= mi;
    }
  }
  baseCache = { key, sensors, zA, w };
  return baseCache;
}

function addSource(sensors: Complex[], g: Float64Array, z: Complex, amp: number) {
  const T = z.re.length;
  for (let c = 0; c < sensors.length; c++) {
    const k = g[c] * amp;
    if (k === 0) continue;
    const sr = sensors[c].re;
    const si = sensors[c].im;
    for (let t = 0; t < T; t++) {
      sr[t] += k * z.re[t];
      si[t] += k * z.im[t];
    }
  }
}

/**
 * Simulated scalp analytic signals (µV) and the source signals of A and B (unit RMS). The
 * background (A, C, 300 background sources, sensor noise) is cached, so changing the coupling or
 * the lag only recomputes B. B = c e^{−iθ} A + √(1−c²) w: B lags A by θ.
 */
export function simulateConn(lf: Leadfield, sites: ConnSites, cfg: ConnConfig, opts: SimOptions): { sensors: Complex[]; zA: Complex; zB: Complex } {
  const b = baseSim(lf, sites, cfg, opts);
  const { zA, w } = b;
  let zB: Complex;
  if (opts.envelopeOnly) zB = w;
  else {
    const c = cfg.coupling;
    const th = (-cfg.lagDeg * Math.PI) / 180;
    const cs = Math.cos(th);
    const sn = Math.sin(th);
    const q = Math.sqrt(1 - c * c);
    zB = {
      re: zA.re.map((v, t) => c * (cs * v - sn * zA.im[t]) + q * w.re[t]),
      im: zA.re.map((v, t) => c * (sn * v + cs * zA.im[t]) + q * w.im[t]),
    };
  }
  const sensors = b.sensors.map((s) => ({ re: Float64Array.from(s.re), im: Float64Array.from(s.im) }));
  addSource(sensors, col(lf, sites.B), zB, cfg.ampB);
  return { sensors, zA, zB };
}

/** Source analytic signals at chosen sources: rows of K applied to the complex sensor signals. */
export function projectComplex(K: ArrayLike<number>, nChan: number, rows: ArrayLike<number>, sensors: Complex[]): Complex[] {
  const T = sensors[0].re.length;
  return Array.from(rows, (s) => {
    const re = new Float64Array(T);
    const im = new Float64Array(T);
    for (let c = 0; c < nChan; c++) {
      const k = K[s * nChan + c];
      if (k === 0) continue;
      const sr = sensors[c].re;
      const si = sensors[c].im;
      for (let t = 0; t < T; t++) {
        re[t] += k * sr[t];
        im[t] += k * si[t];
      }
    }
    return { re, im };
  });
}
