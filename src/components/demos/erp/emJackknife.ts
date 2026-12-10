/**
 * Simulation for the jackknife demo of the "Measuring ERPs" page: participants with their own P3
 * latency and amplitude; in condition B the P3 is later by a fixed shift.
 */
import { fractionalAreaLatency, fractionalPeakLatency, jackknifeT, leaveOneOut, retrieveSubjectScores } from '../../../lib/dsp/erpMeasures';
import { pTwoSided, tTestRel } from '../../../lib/dsp/stats';
import { EM_TIMES, emAverage, emWaveform } from './emSim';

export const T0 = 0.25;
export const T1 = 0.75;
export const N_EXP = 300;
export type Measure = 'fpl' | 'fal';

export interface Params {
  nSubj: number;
  nTrials: number;
  noiseSd: number;
  shift: number; // s
  latSd: number; // s
  measure: Measure;
}

export function measureFn(m: Measure) {
  return (x: ArrayLike<number>) => (m === 'fpl' ? fractionalPeakLatency(x, EM_TIMES, T0, T1, 0.5, 'pos') : fractionalAreaLatency(x, EM_TIMES, T0, T1, 0.5, 'pos'));
}

/** One simulated experiment: averages per participant and condition. */
export function experiment(p: Params, randn: () => number) {
  const a: Float64Array[] = [];
  const b: Float64Array[] = [];
  for (let s = 0; s < p.nSubj; s++) {
    const off = p.latSd * randn();
    const scale = Math.max(0.3, 1 + 0.25 * randn());
    a.push(emAverage(emWaveform(off, scale), p.nTrials, p.noiseSd, randn));
    b.push(emAverage(emWaveform(off + p.shift, scale), p.nTrials, p.noiseSd, randn));
  }
  return { a, b };
}

export function analyse(a: Float64Array[], b: Float64Array[], m: Measure) {
  const f = measureFn(m);
  const la = a.map(f);
  const lb = b.map(f);
  const ok = la.every(Number.isFinite) && lb.every(Number.isFinite);
  const single = ok ? tTestRel(lb, la) : null;
  const d = lb.map((v, i) => v - la[i]);
  const ja = leaveOneOut(a).map(f);
  const jb = leaveOneOut(b).map(f);
  const J = jb.map((v, i) => v - ja[i]);
  const jkOk = J.every(Number.isFinite);
  const jk = jkOk ? jackknifeT(J) : null;
  return { d, J, single, jk, jkP: jk ? pTwoSided(jk.t, jk.df) : NaN, retrieved: jkOk ? retrieveSubjectScores(J) : [] };
}

/** Incremental Monte Carlo: proportion of experiments with p < .05 for each method; call step() until finished. */
export function jackknifeRun(p: Params, nExp: number, randn: () => number) {
  let sig1 = 0;
  let sigJ = 0;
  let fail1 = 0;
  let done = 0;
  return {
    step(k: number) {
      for (let j = 0; j < k && done < nExp; j++, done++) {
        const { a, b } = experiment(p, randn);
        const r = analyse(a, b, p.measure);
        if (!r.single) fail1++;
        else if (r.single.p < 0.05) sig1++;
        if (r.jk && r.jkP < 0.05) sigJ++;
      }
      return { done, finished: done >= nExp, sig1: sig1 / done, sigJ: sigJ / done, fail1 };
    },
  };
}

/** Synchronous version (tests). */
export function jackknifePower(p: Params, nExp: number, randn: () => number) {
  return jackknifeRun(p, nExp, randn).step(nExp);
}
