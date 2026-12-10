/**
 * Volume conduction without any coupling: independent sources mixed into the electrodes by a
 * leadfield, and the coherence and wPLI matrices this produces.
 *
 * Each source is a complex Gaussian Fourier coefficient per sample (one sample = one epoch at one
 * frequency bin), independent across sources and samples: white, uncoupled activity.
 */
import { gaussian, rng } from '../../../lib/dsp/random';

export interface CrossMeasures {
  /** |coherency| (n × n, row-major; 1 on the diagonal). */
  coh: Float64Array;
  /** Weighted phase lag index (0 on the diagonal). */
  wpli: Float64Array;
}

/** Coherence and wPLI from complex samples X[c] (re, im arrays of equal length). */
export function crossMeasures(re: Float64Array[], im: Float64Array[]): CrossMeasures {
  const n = re.length;
  const T = re[0].length;
  const coh = new Float64Array(n * n);
  const wpli = new Float64Array(n * n);
  const pw = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let t = 0; t < T; t++) s += re[i][t] * re[i][t] + im[i][t] * im[i][t];
    pw[i] = s;
  }
  for (let i = 0; i < n; i++) {
    coh[i * n + i] = 1;
    for (let j = i + 1; j < n; j++) {
      let sr = 0;
      let si = 0;
      let sa = 0;
      for (let t = 0; t < T; t++) {
        // x_i * conj(x_j)
        const r = re[i][t] * re[j][t] + im[i][t] * im[j][t];
        const q = im[i][t] * re[j][t] - re[i][t] * im[j][t];
        sr += r;
        si += q;
        sa += Math.abs(q);
      }
      const c = Math.hypot(sr, si) / Math.sqrt(pw[i] * pw[j] || 1);
      const w = sa > 0 ? Math.abs(si) / sa : 0;
      coh[i * n + j] = coh[j * n + i] = c;
      wpli[i * n + j] = wpli[j * n + i] = w;
    }
  }
  return { coh, wpli };
}

/**
 * Independent sources at `nSources` randomly chosen columns of G (nChan × nSrc, row-major,
 * average-referenced), `nSamples` complex samples each, plus white sensor noise so that the
 * signal-to-noise amplitude ratio (RMS over channels and samples) is `snr`; the noise is
 * average-referenced too.
 */
export function simulateIndependent(
  G: ArrayLike<number>,
  nChan: number,
  nSrc: number,
  opts: { nSources: number; nSamples?: number; snr: number; seed?: number },
): CrossMeasures & { sources: number[] } {
  const T = opts.nSamples ?? 300;
  const r = rng(opts.seed ?? 1);
  const g = gaussian(r);
  // choose sources without replacement
  const pool = Array.from({ length: nSrc }, (_, i) => i);
  const k = Math.min(opts.nSources, nSrc);
  for (let i = 0; i < k; i++) {
    const j = i + Math.floor(r() * (nSrc - i));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  const sources = pool.slice(0, k);
  const re = Array.from({ length: nChan }, () => new Float64Array(T));
  const im = Array.from({ length: nChan }, () => new Float64Array(T));
  const sr = new Float64Array(T);
  const si = new Float64Array(T);
  for (const s of sources) {
    for (let t = 0; t < T; t++) {
      sr[t] = g();
      si[t] = g();
    }
    for (let c = 0; c < nChan; c++) {
      const w = G[c * nSrc + s];
      if (w === 0) continue;
      const xr = re[c];
      const xi = im[c];
      for (let t = 0; t < T; t++) {
        xr[t] += w * sr[t];
        xi[t] += w * si[t];
      }
    }
  }
  let p = 0;
  for (let c = 0; c < nChan; c++) for (let t = 0; t < T; t++) p += re[c][t] ** 2 + im[c][t] ** 2;
  const sig = Math.sqrt(p / (nChan * T));
  const sdn = sig / opts.snr / Math.SQRT2; // per real/imaginary part
  const nr = new Float64Array(nChan);
  const ni = new Float64Array(nChan);
  for (let t = 0; t < T; t++) {
    let mr = 0;
    let mi = 0;
    for (let c = 0; c < nChan; c++) {
      nr[c] = g() * sdn;
      ni[c] = g() * sdn;
      mr += nr[c] / nChan;
      mi += ni[c] / nChan;
    }
    for (let c = 0; c < nChan; c++) {
      re[c][t] += nr[c] - mr;
      im[c][t] += ni[c] - mi;
    }
  }
  return { ...crossMeasures(re, im), sources };
}
