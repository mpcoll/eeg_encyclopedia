/**
 * Frequency-domain simulations for the connectivity pages. Each epoch is reduced to one complex
 * Fourier coefficient per signal at the frequency of interest (what a taper or wavelet returns), so
 * cross-spectra and every measure are exact functions of the drawn numbers. The random numbers come
 * from src/lib/dsp/random.ts in a fixed order, so the Python code panels (which port that generator)
 * reproduce the browser's values exactly.
 */
import { gaussian, rng } from '../../../lib/dsp/random';
import { connFromSamples, type ConnMethod } from '../../../lib/dsp/connectivity';

export interface PairParams {
  nEpochs: number;
  /** Correlation of the two underlying sources, 0 (independent) to 1 (one source, delayed). */
  coupling: number;
  /** Phase lag of the second source behind the first, degrees. */
  lagDeg: number;
  /** Signal-to-noise power ratio in each channel (linear); Infinity = no noise. */
  snr: number;
  /** Fraction of channel x that leaks, at zero lag, into channel y (volume conduction). */
  mix: number;
  seed: number;
}

export interface PairSample {
  xr: Float64Array;
  xi: Float64Array;
  yr: Float64Array;
  yi: Float64Array;
}

const H = Math.SQRT1_2;

/**
 * Per epoch, eight standard normal draws in this order: source 1 (re, im), independent part of
 * source 2 (re, im), noise in x (re, im), noise in y (re, im). Complex values have unit variance.
 *   s2 = c·e^{−iφ}·s1 + √(1−c²)·z,   x = s1 + σ n1,   y = (1−m)(s2 + σ n2) + m·x,   σ = 1/√snr.
 */
export function simulatePair(p: PairParams): PairSample {
  const g = gaussian(rng(p.seed));
  const n = p.nEpochs;
  const out: PairSample = { xr: new Float64Array(n), xi: new Float64Array(n), yr: new Float64Array(n), yi: new Float64Array(n) };
  const phi = (p.lagDeg * Math.PI) / 180;
  const cr = p.coupling * Math.cos(phi);
  const ci = -p.coupling * Math.sin(phi);
  const r = Math.sqrt(Math.max(0, 1 - p.coupling * p.coupling));
  const sigma = Number.isFinite(p.snr) ? 1 / Math.sqrt(p.snr) : 0;
  for (let e = 0; e < n; e++) {
    const s1r = H * g();
    const s1i = H * g();
    const zr = H * g();
    const zi = H * g();
    const n1r = H * g();
    const n1i = H * g();
    const n2r = H * g();
    const n2i = H * g();
    const s2r = cr * s1r - ci * s1i + r * zr;
    const s2i = cr * s1i + ci * s1r + r * zi;
    const xr = s1r + sigma * n1r;
    const xi = s1i + sigma * n1i;
    out.xr[e] = xr;
    out.xi[e] = xi;
    out.yr[e] = (1 - p.mix) * (s2r + sigma * n2r) + p.mix * xr;
    out.yi[e] = (1 - p.mix) * (s2i + sigma * n2i) + p.mix * xi;
  }
  return out;
}

/** Per-epoch cross-spectrum x·ȳ and auto-spectra. */
export function pairCross(s: PairSample) {
  const n = s.xr.length;
  const sr = new Float64Array(n);
  const si = new Float64Array(n);
  const sxx = new Float64Array(n);
  const syy = new Float64Array(n);
  for (let e = 0; e < n; e++) {
    sr[e] = s.xr[e] * s.yr[e] + s.xi[e] * s.yi[e];
    si[e] = s.xi[e] * s.yr[e] - s.xr[e] * s.yi[e];
    sxx[e] = s.xr[e] ** 2 + s.xi[e] ** 2;
    syy[e] = s.yr[e] ** 2 + s.yi[e] ** 2;
  }
  return { sr, si, sxx, syy };
}

export function pairMeasures(s: PairSample, methods: ConnMethod[]): Record<string, number> {
  const c = pairCross(s);
  const out: Record<string, number> = {};
  for (const m of methods) out[m] = connFromSamples(c.sr, c.si, c.sxx, c.syy, m);
  return out;
}

/** Complex coherency (mean cross-spectrum over the geometric mean of the mean auto-spectra). */
export function pairCoherency(s: PairSample): { re: number; im: number } {
  const c = pairCross(s);
  let a = 0;
  let b = 0;
  let px = 0;
  let py = 0;
  for (let e = 0; e < c.sr.length; e++) {
    a += c.sr[e];
    b += c.si[e];
    px += c.sxx[e];
    py += c.syy[e];
  }
  const d = Math.sqrt(px * py) || 1;
  return { re: a / d, im: b / d };
}

/** Mean and 5th/95th percentiles of measures over `reps` simulations (seeds seed0 … seed0 + reps − 1). */
export function measureDistribution(p: Omit<PairParams, 'seed'>, methods: ConnMethod[], reps: number, seed0: number) {
  const vals: Record<string, number[]> = {};
  for (const m of methods) vals[m] = [];
  for (let k = 0; k < reps; k++) {
    const r = pairMeasures(simulatePair({ ...p, seed: seed0 + k }), methods);
    for (const m of methods) vals[m].push(r[m]);
  }
  const out: Record<string, { mean: number; lo: number; hi: number }> = {};
  for (const m of methods) {
    const v = vals[m].slice().sort((a, b) => a - b);
    out[m] = { mean: v.reduce((s, x) => s + x, 0) / v.length, lo: v[Math.floor(0.05 * (v.length - 1))], hi: v[Math.ceil(0.95 * (v.length - 1))] };
  }
  return out;
}

// --- Scalp simulation for volume conduction ------------------------------------------------------

export interface ScalpSimParams {
  /** Average-referenced gain, nChan × nSrc row-major (µV per nA·m). */
  G: ArrayLike<number>;
  nChan: number;
  nSrc: number;
  /** Source A (vertex) and its RMS amplitude (nA·m). */
  a: number;
  ampA: number;
  /** Optional source B, coupled to A with correlation `coupling` and lag `lagDeg` (B lags A). */
  b?: number;
  ampB?: number;
  coupling?: number;
  lagDeg?: number;
  /** Background: vertices of independent sources and their RMS amplitude (nA·m). */
  background: number[];
  ampBg: number;
  /** White sensor noise RMS (µV), average-referenced. */
  noise: number;
  nEpochs: number;
  seed: number;
}

/** Random distinct vertices (for the background), drawn with rng(seed). */
export function pickBackground(nSrc: number, count: number, seed: number, exclude: number[] = []): number[] {
  const r = rng(seed);
  const out: number[] = [];
  const used = new Set(exclude);
  while (out.length < count) {
    const v = Math.floor(r() * nSrc);
    if (!used.has(v)) {
      used.add(v);
      out.push(v);
    }
  }
  return out;
}

/**
 * Complex scalp coefficients X[e][c] at one frequency. Draws per epoch, in order: A (re, im),
 * the independent part of B (re, im; drawn even without B), each background source (re, im),
 * then sensor noise channel by channel (re, im). Complex draws have unit variance.
 */
export function simulateScalp(p: ScalpSimParams): { re: Float64Array[]; im: Float64Array[] } {
  const g = gaussian(rng(p.seed));
  const { nChan, nSrc, G } = p;
  const col = (v: number) => Float64Array.from({ length: nChan }, (_, c) => G[c * nSrc + v]);
  const gA = col(p.a);
  const gB = p.b !== undefined ? col(p.b) : null;
  const gBg = p.background.map(col);
  const c = p.coupling ?? 0;
  const phi = ((p.lagDeg ?? 0) * Math.PI) / 180;
  const r = Math.sqrt(Math.max(0, 1 - c * c));
  const re: Float64Array[] = [];
  const im: Float64Array[] = [];
  for (let e = 0; e < p.nEpochs; e++) {
    const xr = new Float64Array(nChan);
    const xi = new Float64Array(nChan);
    const ar = H * g();
    const ai = H * g();
    const zr = H * g();
    const zi = H * g();
    for (let k = 0; k < nChan; k++) {
      xr[k] += p.ampA * ar * gA[k];
      xi[k] += p.ampA * ai * gA[k];
    }
    if (gB) {
      const ampB = p.ampB ?? p.ampA;
      // s_B = c e^{−iφ} s_A + √(1−c²) z
      const br = c * (Math.cos(phi) * ar + Math.sin(phi) * ai) + r * zr;
      const bi = c * (Math.cos(phi) * ai - Math.sin(phi) * ar) + r * zi;
      for (let k = 0; k < nChan; k++) {
        xr[k] += ampB * br * gB[k];
        xi[k] += ampB * bi * gB[k];
      }
    }
    for (const gb of gBg) {
      const br = H * g();
      const bi = H * g();
      for (let k = 0; k < nChan; k++) {
        xr[k] += p.ampBg * br * gb[k];
        xi[k] += p.ampBg * bi * gb[k];
      }
    }
    let mr = 0;
    let mi = 0;
    const nr = new Float64Array(nChan);
    const ni = new Float64Array(nChan);
    for (let k = 0; k < nChan; k++) {
      nr[k] = H * g();
      ni[k] = H * g();
      mr += nr[k];
      mi += ni[k];
    }
    mr /= nChan;
    mi /= nChan;
    for (let k = 0; k < nChan; k++) {
      xr[k] += p.noise * (nr[k] - mr);
      xi[k] += p.noise * (ni[k] - mi);
    }
    re.push(xr);
    im.push(xi);
  }
  return { re, im };
}

/** Seed-to-every-channel connectivity from complex scalp coefficients X[e][c]. */
export function seedMaps(X: { re: Float64Array[]; im: Float64Array[] }, seed: number, methods: ConnMethod[]): Record<string, Float64Array> {
  const nE = X.re.length;
  const nChan = X.re[0].length;
  const out: Record<string, Float64Array> = {};
  for (const m of methods) out[m] = new Float64Array(nChan);
  const sr = new Float64Array(nE);
  const si = new Float64Array(nE);
  const sxx = new Float64Array(nE);
  const syy = new Float64Array(nE);
  for (let j = 0; j < nChan; j++) {
    for (let e = 0; e < nE; e++) {
      const ar = X.re[e][seed];
      const ai = X.im[e][seed];
      const br = X.re[e][j];
      const bi = X.im[e][j];
      sr[e] = ar * br + ai * bi;
      si[e] = ai * br - ar * bi;
      sxx[e] = ar * ar + ai * ai;
      syy[e] = br * br + bi * bi;
    }
    for (const m of methods) out[m][j] = j === seed ? NaN : connFromSamples(sr, si, sxx, syy, m);
  }
  return out;
}

/** Parameters of the volume-conduction demo on connectivity-intro (shared with its code panel). */
export const VC = {
  /** Left and right precentral gyrus (ico-4 vertices of the shared template). */
  a: 646,
  b: 2939,
  ampA: 20,
  ampB: 20,
  coupling: 0.7,
  nBackground: 200,
  ampBg: 5,
  noise: 0.5,
  bgSeed: 11,
  seed: 1,
};

// --- Sample-size bias demo (phase-synchrony page) ---------------------------------------------------
export const BIAS_N = [5, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400];
export const BIAS_REPS = 200;
export type BiasScenario = 'null' | 'coupled';
export const BIAS_SCEN: Record<BiasScenario, { coupling: number; lagDeg: number; snr: number; mix: number }> = {
  null: { coupling: 0, lagDeg: 0, snr: Infinity, mix: 0 },
  coupled: { coupling: 0.3, lagDeg: 60, snr: Infinity, mix: 0 },
};

