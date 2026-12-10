/**
 * Phase-amplitude coupling (PAC).
 *
 * Pipeline, as most toolboxes do it: band-pass the signal twice with MNE's default zero-phase FIR
 * filter (mne.filter.filter_data, firwin design, Hamming window), take the analytic signal of each
 * with the FFT (scipy.signal.hilbert; exact here because the demos use power-of-two lengths), keep
 * the phase of the slow band and the amplitude envelope of the fast band, drop the filter edges,
 * then compute a coupling estimator:
 *
 * - mvl:     mean vector length |mean(A·e^{iφ})| (Canolty et al., 2006), in the amplitude's units
 * - mvlNorm: the same divided by the amplitude's RMS, |Σ A·e^{iφ}| / (√n ‖A‖)
 *            (direct PAC estimator, Özkurt & Schnitzler, 2011; pactools 'ozkurt')
 * - dpac:    debiased MVL |mean(A·(e^{iφ} − mean e^{iφ}))| (van Driel et al., 2015)
 * - mi:      modulation index, KL divergence of the phase-binned amplitude distribution from the
 *            uniform one, divided by log(nBins) (Tort et al., 2010; 18 bins)
 * - plv:     phase-locking value between φ and the phase of the amplitude envelope filtered in
 *            the phase band (Penny et al., 2008; Cohen, 2008)
 * - glm:     R² of the regression A = β0 + β1 cos φ + β2 sin φ (Penny et al., 2008; pactools 'penny')
 *
 * Significance by surrogates: the amplitude series is cut at a random point and its two parts
 * swapped (a circular shift by at least `minShift` samples), which keeps both series intact and
 * breaks only their alignment.
 */
import { firFilter, mneFir } from './filterDesign';
import { analyticFFT, bandNoise, colouredNoise } from './simulate';
import { nextPow2 } from './fft';
import { rng } from './random';

export type PacEstimator = 'mvl' | 'mvlNorm' | 'dpac' | 'mi' | 'plv' | 'glm';
export const PAC_ESTIMATORS: PacEstimator[] = ['mvl', 'mvlNorm', 'dpac', 'mi', 'plv', 'glm'];
export const PAC_LABELS: Record<PacEstimator, string> = {
  mvl: 'MVL',
  mvlNorm: 'MVL, amplitude-normalized',
  dpac: 'MVL, debiased (dPAC)',
  mi: 'Modulation index (MI)',
  plv: 'PLV',
  glm: 'GLM (R²)',
};

export const N_BINS = 18;

/** A band-pass design: pass band and transition widths (Hz), as given to mne.filter.filter_data. */
export interface Band {
  lo: number;
  hi: number;
  lTrans: number;
  hTrans: number;
}

/** Phase band: f ± 1 Hz with 1 Hz transitions (−6 dB points at f ± 1.5 Hz). */
export function phaseBand(f: number): Band {
  return { lo: f - 1, hi: f + 1, lTrans: 1, hTrans: 1 };
}

/** Amplitude band: centre ± width/2, transitions of max(2, width/4) Hz. */
export function ampBand(centre: number, width: number): Band {
  const t = Math.max(2, width / 4);
  return { lo: centre - width / 2, hi: centre + width / 2, lTrans: t, hTrans: t };
}

const designCache = new Map<string, Float64Array>();
function design(sfreq: number, b: Band): Float64Array {
  const key = `${sfreq}|${b.lo}|${b.hi}|${b.lTrans}|${b.hTrans}`;
  let h = designCache.get(key);
  if (!h) {
    h = mneFir({ sfreq, lFreq: b.lo, hFreq: b.hi, lTrans: b.lTrans, hTrans: b.hTrans }).h;
    designCache.set(key, h);
  }
  return h;
}

/** Zero-phase band-pass (MNE's filter_data) followed by the FFT analytic signal. */
export function bandAnalytic(x: ArrayLike<number>, sfreq: number, b: Band): { re: Float64Array; im: Float64Array } {
  if (nextPow2(x.length) !== x.length) throw new Error('bandAnalytic: length must be a power of two');
  const y = firFilter(design(sfreq, b), x, 'zero', true);
  return analyticFFT(y);
}

export function angleOf(z: { re: Float64Array; im: Float64Array }, i0 = 0, i1 = z.re.length): Float64Array {
  const out = new Float64Array(i1 - i0);
  for (let i = i0; i < i1; i++) out[i - i0] = Math.atan2(z.im[i], z.re[i]);
  return out;
}

export function absOf(z: { re: Float64Array; im: Float64Array }, i0 = 0, i1 = z.re.length): Float64Array {
  const out = new Float64Array(i1 - i0);
  for (let i = i0; i < i1; i++) out[i - i0] = Math.hypot(z.re[i], z.im[i]);
  return out;
}

/** Phase, amplitude and phase of the amplitude envelope for one pair, edges removed. */
export interface PacSignals {
  phase: Float64Array;
  amp: Float64Array;
  /** Phase of the amplitude envelope filtered in the phase band (for the PLV). */
  ampPhase: Float64Array;
}

export function pacSignals(
  x: ArrayLike<number>,
  sfreq: number,
  pBand: Band,
  aBand: Band,
  edge: number,
  opts: { withAmpPhase?: boolean } = {},
): PacSignals {
  const n = x.length;
  const zp = bandAnalytic(x, sfreq, pBand);
  const za = bandAnalytic(x, sfreq, aBand);
  const phase = angleOf(zp, edge, n - edge);
  const ampFull = absOf(za);
  const amp = ampFull.slice(edge, n - edge);
  let ampPhase: Float64Array = new Float64Array(0);
  if (opts.withAmpPhase !== false) ampPhase = angleOf(bandAnalytic(ampFull, sfreq, pBand), edge, n - edge);
  return { phase, amp, ampPhase };
}

/**
 * Is an amplitude band usable for this phase frequency? Its lower edge must lie above the phase
 * band (f_phase + 2 Hz) and leave room for the lower transition band (stop frequency ≥ 0).
 */
export function ampBandValid(fPhase: number, fAmp: number, width: number): boolean {
  const b = ampBand(fAmp, width);
  return b.lo >= fPhase + 2 && b.lo - b.lTrans >= 0;
}

/** Bin index (0..nBins−1) of each phase, bins of equal width from −π to π (numpy.digitize). */
export function phaseBins(phase: ArrayLike<number>, nBins = N_BINS): Int32Array {
  const out = new Int32Array(phase.length);
  const w = (2 * Math.PI) / nBins;
  for (let i = 0; i < phase.length; i++) {
    let b = Math.floor((phase[i] + Math.PI) / w);
    if (b < 0) b = 0;
    if (b >= nBins) b = nBins - 1;
    out[i] = b;
  }
  return out;
}

/** Mean amplitude in each phase bin, normalized to sum to 1. */
export function binnedAmplitude(bins: Int32Array, amp: ArrayLike<number>, nBins = N_BINS, shift = 0): Float64Array {
  const sums = new Float64Array(nBins);
  const counts = new Float64Array(nBins);
  const n = amp.length;
  for (let i = 0; i < n; i++) {
    let j = i + shift;
    if (j >= n) j -= n;
    sums[bins[i]] += amp[j];
    counts[bins[i]]++;
  }
  let tot = 0;
  for (let b = 0; b < nBins; b++) {
    sums[b] = counts[b] ? sums[b] / counts[b] : 0;
    tot += sums[b];
  }
  for (let b = 0; b < nBins; b++) sums[b] /= tot;
  return sums;
}

/** Tort et al. (2010) modulation index from a normalized amplitude distribution. */
export function miFromDist(p: ArrayLike<number>): number {
  const nb = p.length;
  let kl = 0;
  for (let b = 0; b < nb; b++) if (p[b] > 0) kl += p[b] * Math.log(p[b] * nb);
  return kl / Math.log(nb);
}

/**
 * Precomputed phase quantities, so that an estimator can be evaluated quickly for the observed
 * alignment and for many circular shifts of the amplitude.
 */
export interface PacPrep {
  n: number;
  cos: Float64Array;
  sin: Float64Array;
  bins: Int32Array;
  meanCos: number;
  meanSin: number;
  /** Inverse of [[n, Σc, Σs], [Σc, Σcc, Σcs], [Σs, Σcs, Σss]] for the GLM. */
  glmInv: number[];
  amp: Float64Array;
  /** cos and sin of the phase of the amplitude envelope (empty when not needed). */
  ampCos: Float64Array;
  ampSin: Float64Array;
  ampSq: number;
  ampSum: number;
  ampVar: number;
}

function inv3(m: number[]): number[] {
  const [a, b, c, d, e, f, g, h, k] = m;
  const A = e * k - f * h;
  const B = -(d * k - f * g);
  const C = d * h - e * g;
  const det = a * A + b * B + c * C;
  return [A / det, -(b * k - c * h) / det, (b * f - c * e) / det, B / det, (a * k - c * g) / det, -(a * f - c * d) / det, C / det, -(a * h - b * g) / det, (a * e - b * d) / det];
}

export function preparePac(s: PacSignals, nBins = N_BINS): PacPrep {
  const n = s.phase.length;
  const cos = new Float64Array(n);
  const sin = new Float64Array(n);
  let sc = 0;
  let ss = 0;
  let scc = 0;
  let scs = 0;
  let sss = 0;
  for (let i = 0; i < n; i++) {
    const c = Math.cos(s.phase[i]);
    const si = Math.sin(s.phase[i]);
    cos[i] = c;
    sin[i] = si;
    sc += c;
    ss += si;
    scc += c * c;
    scs += c * si;
    sss += si * si;
  }
  let ampSum = 0;
  let ampSq = 0;
  for (let i = 0; i < n; i++) {
    ampSum += s.amp[i];
    ampSq += s.amp[i] * s.amp[i];
  }
  const mean = ampSum / n;
  return {
    n,
    cos,
    sin,
    bins: phaseBins(s.phase, nBins),
    meanCos: sc / n,
    meanSin: ss / n,
    glmInv: inv3([n, sc, ss, sc, scc, scs, ss, scs, sss]),
    amp: s.amp,
    ampCos: Float64Array.from(s.ampPhase, Math.cos),
    ampSin: Float64Array.from(s.ampPhase, Math.sin),
    ampSq,
    ampSum,
    ampVar: ampSq / n - mean * mean,
  };
}

/** One estimator, with the amplitude (and its phase) circularly shifted by `shift` samples. */
export function pacValue(p: PacPrep, est: PacEstimator, shift = 0, nBins = N_BINS): number {
  const { n, cos, sin, amp } = p;
  if (est === 'mi') return miFromDist(binnedAmplitude(p.bins, amp, nBins, shift));
  if (est === 'plv') {
    if (p.ampCos.length !== n) return NaN;
    // Σ e^{i(φ_i − ψ_j)} = Σ (cos φ cos ψ + sin φ sin ψ) + i (sin φ cos ψ − cos φ sin ψ)
    let r = 0;
    let im = 0;
    const { ampCos, ampSin } = p;
    for (let i = 0; i < n; i++) {
      let j = i + shift;
      if (j >= n) j -= n;
      r += cos[i] * ampCos[j] + sin[i] * ampSin[j];
      im += sin[i] * ampCos[j] - cos[i] * ampSin[j];
    }
    return Math.hypot(r, im) / n;
  }
  // Σ A·cos φ, Σ A·sin φ for the shifted amplitude
  let ac = 0;
  let as = 0;
  for (let i = 0; i < n; i++) {
    let j = i + shift;
    if (j >= n) j -= n;
    ac += amp[j] * cos[i];
    as += amp[j] * sin[i];
  }
  if (est === 'mvl') return Math.hypot(ac, as) / n;
  if (est === 'mvlNorm') return Math.hypot(ac, as) / Math.sqrt(n * p.ampSq);
  if (est === 'dpac') {
    const m = p.ampSum / n;
    return Math.hypot(ac / n - m * p.meanCos, as / n - m * p.meanSin);
  }
  // GLM: β = (XᵀX)⁻¹ XᵀA with X = [1, cos, sin]; R² = 1 − var(residual)/var(A)
  const v = [p.ampSum, ac, as];
  const M = p.glmInv;
  const b0 = M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
  const b1 = M[3] * v[0] + M[4] * v[1] + M[5] * v[2];
  const b2 = M[6] * v[0] + M[7] * v[1] + M[8] * v[2];
  // Σ fitted² − n·mean² equals the explained sum of squares for least squares with an intercept.
  const explained = b0 * v[0] + b1 * v[1] + b2 * v[2] - (p.ampSum * p.ampSum) / n;
  return explained / n / p.ampVar;
}

/** Random circular shifts for surrogates, each at least `minShift` samples from zero. */
export function surrogateShifts(n: number, nSurr: number, minShift: number, seed = 7): Int32Array {
  const r = rng(seed);
  const out = new Int32Array(nSurr);
  const span = n - 2 * minShift;
  for (let k = 0; k < nSurr; k++) out[k] = minShift + Math.floor(r() * span);
  return out;
}

export interface PacStat {
  value: number;
  /** Surrogate mean and SD, z-score and one-sided p (with the +1 correction). */
  surrMean: number;
  surrSd: number;
  z: number;
  p: number;
}

export function pacStat(p: PacPrep, est: PacEstimator, shifts: ArrayLike<number>): PacStat {
  const value = pacValue(p, est);
  let m = 0;
  let m2 = 0;
  let ge = 0;
  const ns = shifts.length;
  for (let k = 0; k < ns; k++) {
    const v = pacValue(p, est, shifts[k]);
    m += v;
    m2 += v * v;
    if (v >= value) ge++;
  }
  m /= ns;
  const sd = Math.sqrt(Math.max(0, (m2 - ns * m * m) / (ns - 1)));
  return { value, surrMean: m, surrSd: sd, z: (value - m) / sd, p: (ge + 1) / (ns + 1) };
}

/** Comodulogram of one estimator: rows = amplitude frequencies, columns = phase frequencies. */
export function comodulogram(
  x: ArrayLike<number>,
  sfreq: number,
  phaseFreqs: number[],
  ampFreqs: number[],
  ampWidth: (fPhase: number) => number,
  edge: number,
  est: Exclude<PacEstimator, 'plv'> = 'mi',
): Float64Array[] {
  const n = x.length;
  const phases = phaseFreqs.map((f) => angleOf(bandAnalytic(x, sfreq, phaseBand(f)), edge, n - edge));
  const preps = phases.map((phase) => preparePac({ phase, amp: new Float64Array(phase.length), ampPhase: new Float64Array(0) }));
  const ampCache = new Map<string, Float64Array>();
  const out = ampFreqs.map(() => new Float64Array(phaseFreqs.length));
  phaseFreqs.forEach((fp, j) => {
    const w = ampWidth(fp);
    ampFreqs.forEach((fa, i) => {
      if (!ampBandValid(fp, fa, w)) {
        out[i][j] = NaN;
        return;
      }
      const key = `${fa}|${w}`;
      let amp = ampCache.get(key);
      if (!amp) {
        amp = absOf(bandAnalytic(x, sfreq, ampBand(fa, w)), edge, n - edge);
        ampCache.set(key, amp);
      }
      const base = preps[j];
      let s = 0;
      let s2 = 0;
      for (let k = 0; k < amp.length; k++) {
        s += amp[k];
        s2 += amp[k] * amp[k];
      }
      const p: PacPrep = { ...base, amp, ampSum: s, ampSq: s2, ampVar: s2 / amp.length - (s / amp.length) ** 2 };
      out[i][j] = pacValue(p, est);
    });
  });
  return out;
}

/* ------------------------------------------------------------------ simulation */

export interface PacSimOptions {
  sfreq: number;
  /** Number of samples (power of two). */
  n: number;
  /** Centre of the slow rhythm (Hz); it wanders within ± 1 Hz. */
  fSlow: number;
  slowAmp: number;
  /** Fast activity: band-limited noise in [fFast − fastHalfWidth, fFast + fastHalfWidth]. */
  fFast: number;
  fastHalfWidth: number;
  fastAmp: number;
  /** Coupling strength c: fast amplitude × (1 + c·cos(k(φ − φ0))). */
  coupling: number;
  /** 'mono': one preferred phase (k = 1); 'bi': two, half a cycle apart (k = 2). */
  couplingShape?: 'mono' | 'bi';
  /** Preferred phase φ0 (rad); default π, the trough of the slow rhythm. */
  preferredPhase?: number;
  /**
   * Non-sinusoidal slow rhythm: 0 = sinusoid; towards 1 = sawtooth (a sharp edge once per cycle),
   * Σ_k sharpness^(k−1)·sin(k(φ + π/2))/k for k = 1..20 (k = 1 is the sinusoid itself), on the
   * same phase and envelope.
   */
  sharpness?: number;
  /** 1/f (pink) background noise SD. */
  noise: number;
  seed: number;
}

/** Standard normal samples, as src/lib/dsp/random.ts draws them. */
function gauss(seed: number): () => number {
  const r = rng(seed);
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const s = spare;
      spare = null;
      return s;
    }
    let u = 0;
    while (u === 0) u = r();
    const v = r();
    const rr = Math.sqrt(-2 * Math.log(u));
    spare = rr * Math.sin(2 * Math.PI * v);
    return rr * Math.cos(2 * Math.PI * v);
  };
}

export interface PacSim {
  x: Float64Array;
  slow: Float64Array;
  fast: Float64Array;
  /** True phase of the slow rhythm (analytic signal of the noiseless band-limited rhythm). */
  truePhase: Float64Array;
}

export function simulatePac(o: PacSimOptions): PacSim {
  const randn = gauss(o.seed);
  const n = o.n;
  const base = bandNoise(n, o.sfreq, o.fSlow - 1, o.fSlow + 1, randn);
  const fastC = bandNoise(n, o.sfreq, o.fFast - o.fastHalfWidth, o.fFast + o.fastHalfWidth, randn);
  const bg = colouredNoise(n, 1, randn);
  const z = analyticFFT(base);
  const truePhase = new Float64Array(n);
  const env = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    truePhase[i] = Math.atan2(z.im[i], z.re[i]);
    env[i] = Math.hypot(z.re[i], z.im[i]);
  }
  const sharp = o.sharpness ?? 0;
  const slow = new Float64Array(n);
  if (sharp > 0) {
    // Same instantaneous phase and envelope, sawtooth-like shape. Normalized to the variance of
    // the sinusoidal version so that the slow rhythm keeps its power.
    let v = 0;
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let k = 1; k <= 20; k++) s += (sharp ** (k - 1) / k) * Math.sin(k * (truePhase[i] + Math.PI / 2));
      slow[i] = env[i] * s;
      v += slow[i] * slow[i];
    }
    const g = Math.sqrt(n / v) * o.slowAmp;
    for (let i = 0; i < n; i++) slow[i] *= g;
  } else {
    for (let i = 0; i < n; i++) slow[i] = o.slowAmp * base[i];
  }
  const k = o.couplingShape === 'bi' ? 2 : 1;
  const phi0 = o.preferredPhase ?? Math.PI;
  const fast = new Float64Array(n);
  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    fast[i] = o.fastAmp * (1 + o.coupling * Math.cos(k * (truePhase[i] - phi0))) * fastC[i];
    x[i] = slow[i] + fast[i] + o.noise * bg[i];
  }
  return { x, slow, fast, truePhase };
}
