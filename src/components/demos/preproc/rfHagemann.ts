/**
 * Simulated alpha asymmetry under four reference schemes, in the spirit of Hagemann, Naumann & Thayer
 * (2001): a 32-channel cap recorded against Cz and re-referenced offline to linked mastoids (standing
 * in for the averaged ears), the average reference and the CSD. Each simulated participant has alpha
 * sources under PO3/PO4 (strong) and F3/F4 (weaker), each with its own power, plus background activity.
 * Channel power is computed analytically (independent sources add in power).
 */
import { applyVec, type Matrix } from '../../../lib/dsp/reference';
import { gaussian, rng } from '../../../lib/dsp/random';
import { backgroundLeadField, capElectrodes, dipoleUnder, potentials, schemeMatrix, scalpOf, unitOf, type Dipole, type Scheme } from './rfSim';

export const HG_SCHEMES: Scheme[] = ['cz', 'mastoids', 'average', 'csd'];
/** Alpha sources: posterior (parieto-occipital), central (mu) and frontal, one per hemisphere. */
export const HG_SOURCES = ['PO3', 'PO4', 'C3', 'C4', 'F3', 'F4'] as const;
type Src = (typeof HG_SOURCES)[number];
/** Moment of each alpha source at power 1 (nA·m). */
const Q = 10;
const DEPTH: Record<Src, number> = { PO3: 0.03, PO4: 0.03, C3: 0.025, C4: 0.025, F3: 0.025, F4: 0.025 };

export interface HgParams {
  /** Frontal alpha power relative to posterior (ratio of variances). */
  frontalRatio: number;
  /** Central (mu) alpha power relative to posterior. */
  centralRatio: number;
  nSubjects: number;
  seed: number;
}

export interface HgResult {
  /** Asymmetry ln P(right) − ln P(left) per scheme, per participant. */
  frontal: Record<string, number[]>;
  posterior: Record<string, number[]>;
  /** True source asymmetries, ln σ²(right) − ln σ²(left). */
  trueFrontal: number[];
  truePosterior: number[];
}

interface Pre {
  names: string[];
  /** Per scheme: transformed source fields (sources × channels) and background/sensor power per channel. */
  fields: Record<string, Float64Array[]>;
  bg: Record<string, Float64Array>;
  sensor: Record<string, Float64Array>;
}

let preCache: Pre | null = null;

/** Radial dipole under the named electrode. */
export function sourceDipole(s: Src): Dipole {
  return dipoleUnder(unitOf(s), DEPTH[s], unitOf(s), Q);
}

function precompute(): Pre {
  if (preCache) return preCache;
  const names = capElectrodes('32');
  const scalp = scalpOf('32');
  const g = HG_SOURCES.map((s) => potentials([sourceDipole(s)], names));
  const L = backgroundLeadField(names);
  const fields: Record<string, Float64Array[]> = {};
  const bg: Record<string, Float64Array> = {};
  const sensor: Record<string, Float64Array> = {};
  for (const s of HG_SCHEMES) {
    const M: Matrix = schemeMatrix(s, names, scalp);
    fields[s] = g.map((v) => applyVec(M, v));
    const ML = M.map((r) => {
      const out = new Float64Array(L[0].length);
      for (let j = 0; j < r.length; j++) if (r[j] !== 0) for (let c = 0; c < out.length; c++) out[c] += r[j] * L[j][c];
      return out;
    });
    bg[s] = Float64Array.from(ML, (r) => r.reduce((a, b) => a + b * b, 0));
    sensor[s] = Float64Array.from(M, (r) => r.reduce((a, b) => a + b * b, 0));
  }
  preCache = { names, fields, bg, sensor };
  return preCache;
}

/** Per participant: log power level and asymmetry of each source pair, from a seeded generator. */
export function simulateHagemann(p: HgParams): HgResult {
  const pre = precompute();
  const g = gaussian(rng(p.seed));
  const iF3 = pre.names.indexOf('F3');
  const iF4 = pre.names.indexOf('F4');
  const iP3 = pre.names.indexOf('P3');
  const iP4 = pre.names.indexOf('P4');
  const res: HgResult = { frontal: {}, posterior: {}, trueFrontal: [], truePosterior: [] };
  for (const s of HG_SCHEMES) {
    res.frontal[s] = [];
    res.posterior[s] = [];
  }
  for (let k = 0; k < p.nSubjects; k++) {
    const post = 0.5 * g();
    const aPost = 0.3 * g();
    const cent = post + Math.log(p.centralRatio) + 0.5 * g();
    const aCent = 0.3 * g();
    const front = post + Math.log(p.frontalRatio) + 0.3 * g();
    const aFront = 0.3 * g();
    const bgPow = 0.02 * Math.exp(0.3 * g());
    const sensorPow = 0.25;
    const pw = [
      Math.exp(post - aPost / 2), Math.exp(post + aPost / 2),
      Math.exp(cent - aCent / 2), Math.exp(cent + aCent / 2),
      Math.exp(front - aFront / 2), Math.exp(front + aFront / 2),
    ];
    res.truePosterior.push(aPost);
    res.trueFrontal.push(aFront);
    for (const s of HG_SCHEMES) {
      const f = pre.fields[s];
      const power = (i: number) => {
        let v = bgPow * pre.bg[s][i] + sensorPow * pre.sensor[s][i];
        for (let c = 0; c < pw.length; c++) v += pw[c] * f[c][i] * f[c][i];
        return v;
      };
      res.frontal[s].push(Math.log(power(iF4)) - Math.log(power(iF3)));
      res.posterior[s].push(Math.log(power(iP4)) - Math.log(power(iP3)));
    }
  }
  return res;
}

export function corr(a: number[], b: number[]): number {
  const n = a.length;
  const ma = a.reduce((x, y) => x + y, 0) / n;
  const mb = b.reduce((x, y) => x + y, 0) / n;
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (let i = 0; i < n; i++) {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) ** 2;
    sbb += (b[i] - mb) ** 2;
  }
  return sab / Math.sqrt(saa * sbb);
}
