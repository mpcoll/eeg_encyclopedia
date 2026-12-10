/**
 * Simulation for the classic-result demo of the "Measuring ERPs" page (Luck & Gaspelin, 2017):
 * null experiments, three ways of choosing the measurement window and electrode.
 * Mirrored in Python by windowsCode() in code/erpMeasurement.ts.
 *
 * To keep hundreds of experiments fast, it uses its own time grid: 125 Hz from −200 to 552 ms
 * (the search range ends at 500 ms), with AR(1) noise of the same correlation time as the other
 * demos (a = 0.9² per 8 ms sample).
 */
import { gaussBump } from '../../../lib/dsp/erpMeasures';
import { gaussian, rng } from '../../../lib/dsp/random';
import { tTestRel } from '../../../lib/dsp/stats';

export const W_SFREQ = 125;
export const W_TIMES = Float64Array.from({ length: 95 }, (_, i) => (i - 25) / W_SFREQ); // −0.2 … 0.552 s
export const W_MS = Array.from(W_TIMES, (t) => Math.round(t * 1000));
const NT = W_TIMES.length;
const AR = 0.81;
/** Index of t = 0: the baseline is −200 to 0 ms inclusive. */
const N_BASE = 25;

export const N_TRIALS: [number, number] = [512, 128];
const RHO = 0.5;
export const WIDTH = 0.1;
export const N_EXP = 500;
const SEARCH: [number, number] = [0.05, 0.5];
const CLIP: [number, number] = [0.1, 0.45];
export type Strategy = 'apriori' | 'collapsed' | 'difference';
export const STRATEGIES: Strategy[] = ['apriori', 'collapsed', 'difference'];
export const LABELS: Record<Strategy, string> = { apriori: 'a priori', collapsed: 'collapsed localizer', difference: 'chosen from the difference' };
export const COLORS: Record<Strategy, string> = { apriori: 'var(--c-choose)', collapsed: 'var(--accent)', difference: 'var(--c-pitfall)' };

/**
 * Fast standard-normal numbers for the Monte Carlo: draws from a table of 2^16 Box–Muller samples
 * with a seeded uniform index (millions of draws are needed per run).
 */
const TABLE = (() => {
  const g = gaussian(rng(424242));
  return Float64Array.from({ length: 1 << 16 }, () => g());
})();
function tableRandn(seed: number): () => number {
  const u = rng(seed);
  return () => TABLE[(u() * 65536) | 0];
}

const searchIdx = Array.from(W_TIMES, (t, i) => (t >= SEARCH[0] - 1e-9 && t <= SEARCH[1] + 1e-9 ? i : -1)).filter((i) => i >= 0);

export function makeErp(nElec: number): Float64Array[] {
  const bump = gaussBump(W_TIMES, 5, 0.2, 0.04);
  return Array.from({ length: nElec }, (_, e) => {
    const w = nElec === 1 ? 1 : 1 - (0.7 * e) / (nElec - 1);
    return bump.map((v) => w * v);
  });
}

/** [subject][electrode] averages of n trials; noise correlated across electrodes (RHO). */
function averages(erp: Float64Array[], nSubj: number, n: number, noiseSd: number, randn: () => number): Float64Array[][] {
  const s = noiseSd / Math.sqrt(n);
  const ca = s * Math.sqrt(RHO);
  const cb = s * Math.sqrt(1 - RHO);
  const g = Math.sqrt(1 - AR * AR);
  const common = new Float64Array(NT);
  const out: Float64Array[][] = [];
  for (let subj = 0; subj < nSubj; subj++) {
    let v = randn();
    for (let i = 0; i < NT; i++) {
      v = AR * v + g * randn();
      common[i] = v;
    }
    const row: Float64Array[] = [];
    for (const w of erp) {
      const x = new Float64Array(NT);
      let u = randn();
      let base = 0;
      for (let i = 0; i < NT; i++) {
        u = AR * u + g * randn();
        x[i] = w[i] + ca * common[i] + cb * u;
        if (i <= N_BASE) base += x[i];
      }
      base /= N_BASE + 1;
      for (let i = 0; i < NT; i++) x[i] -= base;
      row.push(x);
    }
    out.push(row);
  }
  return out;
}

/** Mean over the samples with |t − centre| ≤ WIDTH/2. */
function windowMean(x: Float64Array, centre: number): number {
  const i0 = Math.ceil((centre - WIDTH / 2 - W_TIMES[0]) * W_SFREQ - 1e-6);
  const i1 = Math.floor((centre + WIDTH / 2 - W_TIMES[0]) * W_SFREQ + 1e-6);
  let s = 0;
  for (let i = i0; i <= i1; i++) s += x[i];
  return s / (i1 - i0 + 1);
}

function grand(av: Float64Array[][], e: number): Float64Array {
  const g = new Float64Array(NT);
  for (const subj of av) {
    const x = subj[e];
    for (let i = 0; i < NT; i++) g[i] += x[i];
  }
  for (let i = 0; i < NT; i++) g[i] /= av.length;
  return g;
}

/** Electrode and time (within the search range) of the maximum of f(e, i); first maximum on ties. */
function argmax(nElec: number, f: (e: number, i: number) => number): [number, number] {
  let best = -Infinity;
  let be = 0;
  let bi = searchIdx[0];
  for (let e = 0; e < nElec; e++)
    for (const i of searchIdx) {
      const v = f(e, i);
      if (v > best) {
        best = v;
        be = e;
        bi = i;
      }
    }
  return [be, bi];
}

const clip = (t: number) => Math.min(CLIP[1], Math.max(CLIP[0], t));

export function oneExperiment(erp: Float64Array[], nSubj: number, noiseSd: number, randn: () => number) {
  const nElec = erp.length;
  const A = averages(erp, nSubj, N_TRIALS[0], noiseSd, randn);
  const B = averages(erp, nSubj, N_TRIALS[1], noiseSd, randn);
  const gA = Array.from({ length: nElec }, (_, e) => grand(A, e));
  const gB = Array.from({ length: nElec }, (_, e) => grand(B, e));
  const [ce, ci] = argmax(nElec, (e, i) => (gA[e][i] + gB[e][i]) / 2);
  const [de, di] = argmax(nElec, (e, i) => Math.abs(gA[e][i] - gB[e][i]));
  const choice: Record<Strategy, { e: number; c: number }> = {
    apriori: { e: 0, c: 0.2 },
    collapsed: { e: ce, c: clip(W_TIMES[ci]) },
    difference: { e: de, c: clip(W_TIMES[di]) },
  };
  const p = {} as Record<Strategy, number>;
  for (const s of STRATEGIES) {
    const { e, c } = choice[s];
    p[s] = tTestRel(
      A.map((subj) => windowMean(subj[e], c)),
      B.map((subj) => windowMean(subj[e], c)),
    ).p;
  }
  return { gA, gB, choice, p };
}

export type Experiment = ReturnType<typeof oneExperiment>;

/** An incremental Monte Carlo run: call step() repeatedly until done, e.g. between animation frames. */
export function windowsRun(nSubj: number, nElec: number, noiseSd: number, nExp: number, seed: number) {
  const randn = tableRandn(seed);
  const erp = makeErp(nElec);
  const hits: Record<Strategy, number> = { apriori: 0, collapsed: 0, difference: 0 };
  let example: Experiment | null = null;
  let done = 0;
  return {
    step(k: number) {
      for (let j = 0; j < k && done < nExp; j++, done++) {
        const r = oneExperiment(erp, nSubj, noiseSd, randn);
        if (done === 0) example = r;
        for (const s of STRATEGIES) if (r.p[s] < 0.05) hits[s]++;
      }
      return {
        done,
        finished: done >= nExp,
        example,
        rates: { apriori: hits.apriori / done, collapsed: hits.collapsed / done, difference: hits.difference / done },
      };
    },
  };
}

/** Synchronous version (tests): false-positive rate of each strategy and the first experiment. */
export function simulateWindows(nSubj: number, nElec: number, noiseSd: number, nExp: number, seed: number) {
  const r = windowsRun(nSubj, nElec, noiseSd, nExp, seed).step(nExp);
  return { rates: r.rates, example: r.example! };
}
