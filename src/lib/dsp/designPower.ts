/**
 * Design-level simulations on real single trials:
 *  - powerGrid: Monte Carlo power of a within-participant comparison as a function of the number of
 *    participants and trials, using real trial-to-trial noise (pseudo-conditions drawn from one
 *    condition's trials, with a known effect added), in the spirit of Boudewyn et al. (2018).
 *  - rtSplit: stimulus- and response-locked averages of the fast and slow halves of a participant's
 *    trials (median split of the response time).
 */
import { tCrit } from './stats';
import { gaussian, rng } from './random';

export interface PowerParams {
  /** Added effect (µV), the same mean in every participant. */
  delta: number;
  /** SD across participants of their true effect (µV). */
  sdEffect: number;
  nParticipants: number[];
  nTrials: number[];
  nSims: number;
  seed: number;
}

/**
 * Probability that a two-sided paired t-test (alpha .05) on the per-participant difference of two
 * pseudo-conditions of nTrials trials each is significant. Participants are drawn with replacement
 * from the pool; each simulated participant's 2·nTrials trials are drawn without replacement from
 * their own trials (scores = one number per trial, e.g. a mean amplitude).
 * Returns power[i][j] for nParticipants[i], nTrials[j].
 */
export function powerGrid(scores: ArrayLike<number>[], p: PowerParams): number[][] {
  const rand = rng(p.seed);
  const gauss = gaussian(rand);
  const idx = scores.map((s) => Int32Array.from({ length: s.length }, (_, i) => i));
  const out: number[][] = [];
  for (const nP of p.nParticipants) {
    const crit = tCrit(nP - 1);
    const row: number[] = [];
    for (const nT of p.nTrials) {
      let hits = 0;
      const d = new Float64Array(nP);
      for (let sim = 0; sim < p.nSims; sim++) {
        for (let k = 0; k < nP; k++) {
          const s = Math.floor(rand() * scores.length);
          const y = scores[s];
          const ix = idx[s];
          const n = ix.length;
          const m = Math.min(2 * nT, n);
          // partial Fisher–Yates: the first m entries become a random sample without replacement
          for (let i = 0; i < m; i++) {
            const j = i + Math.floor(rand() * (n - i));
            const tmp = ix[i];
            ix[i] = ix[j];
            ix[j] = tmp;
          }
          const h = Math.floor(m / 2);
          let a = 0;
          let b = 0;
          for (let i = 0; i < h; i++) a += y[ix[i]];
          for (let i = h; i < 2 * h; i++) b += y[ix[i]];
          d[k] = a / h - b / h + p.delta + p.sdEffect * gauss();
        }
        let mean = 0;
        for (let k = 0; k < nP; k++) mean += d[k];
        mean /= nP;
        let ss = 0;
        for (let k = 0; k < nP; k++) ss += (d[k] - mean) ** 2;
        const t = mean / Math.sqrt(ss / (nP - 1) / nP);
        if (Math.abs(t) > crit) hits++;
      }
      row.push(hits / p.nSims);
    }
    out.push(row);
  }
  return out;
}

export interface RtSplitInput {
  /** Single trials (µV) of one participant, all on the same time axis. */
  trials: ArrayLike<number>[];
  /** Response time per trial (ms), null when missing. */
  rt: (number | null)[];
  /** Trials to leave out (e.g. flagged for artifacts). */
  exclude?: boolean[];
}

export interface RtSplitResult {
  fastStim: Float64Array;
  slowStim: Float64Array;
  fastResp: Float64Array;
  slowResp: Float64Array;
  /** Median response time (ms) of each half. */
  rtFast: number;
  rtSlow: number;
  nPerHalf: number;
}

/**
 * Median split by response time (fast half = the floor(n/2) fastest trials, slow half = the
 * floor(n/2) slowest), using only trials whose response-locked window [respWin] fits inside the
 * epoch, so that both analyses use the same trials. Response-locked epochs are cut at the sample
 * nearest to the response.
 */
export function rtSplit(x: RtSplitInput, times: Float64Array, respWin: [number, number]): RtSplitResult {
  const fs = 1 / (times[1] - times[0]);
  const tmin = times[0];
  const tmax = times[times.length - 1];
  const keep: number[] = [];
  x.trials.forEach((_, i) => {
    const r = x.rt[i];
    if (x.exclude?.[i] || r === null || r === undefined) return;
    if (r / 1000 + respWin[0] / 1000 >= tmin - 1e-9 && r / 1000 + respWin[1] / 1000 <= tmax + 1e-9) keep.push(i);
  });
  const order = keep.slice().sort((a, b) => (x.rt[a] as number) - (x.rt[b] as number));
  const h = Math.floor(order.length / 2);
  const fast = order.slice(0, h);
  const slow = order.slice(order.length - h);
  const nT = times.length;
  const off0 = Math.round((respWin[0] / 1000) * fs);
  const nR = Math.round(((respWin[1] - respWin[0]) / 1000) * fs) + 1;
  const avg = (ii: number[]) => {
    const o = new Float64Array(nT);
    for (const i of ii) for (let t = 0; t < nT; t++) o[t] += x.trials[i][t] / ii.length;
    return o;
  };
  const avgResp = (ii: number[]) => {
    const o = new Float64Array(nR);
    for (const i of ii) {
      const k = Math.round(((x.rt[i] as number) / 1000 - tmin) * fs) + off0;
      for (let t = 0; t < nR; t++) o[t] += x.trials[i][k + t] / ii.length;
    }
    return o;
  };
  const med = (ii: number[]) => {
    const v = ii.map((i) => x.rt[i] as number).sort((a, b) => a - b);
    const m = v.length;
    return m % 2 ? v[(m - 1) / 2] : (v[m / 2 - 1] + v[m / 2]) / 2;
  };
  return {
    fastStim: avg(fast),
    slowStim: avg(slow),
    fastResp: avgResp(fast),
    slowResp: avgResp(slow),
    rtFast: med(fast),
    rtSlow: med(slow),
    nPerHalf: h,
  };
}
