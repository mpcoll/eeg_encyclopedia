import { describe, expect, it } from 'vitest';
import ref from './fixtures/pac_ref.json';
import {
  ampBand,
  comodulogram,
  pacSignals,
  pacStat,
  pacValue,
  phaseBand,
  preparePac,
  simulatePac,
  surrogateShifts,
  PAC_ESTIMATORS,
  type PacEstimator,
  type PacSimOptions,
} from '../pac';

const SFREQ = 512;
const EDGE = 512;

interface Case {
  name: string;
  opts: Record<string, number | string>;
  x_idx: number[];
  x: number[];
  x_sum: number;
  x_sq: number;
  pairs: {
    fp: number;
    fa: number;
    w: number;
    est: Record<PacEstimator, number>;
    phase_idx: number[];
    phase: number[];
    amp: number[];
    amp_phase: number[];
    amp_sum: number;
    amp_sq: number;
    surrogates?: { n: number; min_shift: number; seed: number; shifts_head: number[]; stats: Record<PacEstimator, { mean: number; sd: number; z: number; p: number }> };
  }[];
  comod: { pf: number[]; af: number[]; width: number; mi: number[][] };
}

function simOpts(o: Case['opts']): PacSimOptions {
  return {
    sfreq: o.sfreq as number,
    n: o.n as number,
    fSlow: o.f_slow as number,
    slowAmp: o.slow_amp as number,
    fFast: o.f_fast as number,
    fastHalfWidth: o.fast_half as number,
    fastAmp: o.fast_amp as number,
    coupling: o.coupling as number,
    noise: o.noise as number,
    seed: o.seed as number,
    couplingShape: (o.shape as 'mono' | 'bi' | undefined) ?? 'mono',
    sharpness: (o.sharpness as number | undefined) ?? 0,
  };
}

const rel = (a: number, b: number) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-12);

describe('phase-amplitude coupling vs MNE + scipy + tensorpac + pactools', () => {
  for (const c of (ref as unknown as { cases: Case[] }).cases) {
    describe(c.name, () => {
      const sim = simulatePac(simOpts(c.opts));
      it('simulation equals the Python port', () => {
        c.x_idx.forEach((i, k) => expect(Math.abs(sim.x[i] - c.x[k])).toBeLessThan(1e-9));
        let s = 0;
        let s2 = 0;
        for (const v of sim.x) {
          s += v;
          s2 += v * v;
        }
        expect(Math.abs(s - c.x_sum)).toBeLessThan(1e-7);
        expect(rel(s2, c.x_sq)).toBeLessThan(1e-10);
      });
      for (const pr of c.pairs) {
        it(`phase ${pr.fp} Hz, amplitude ${pr.fa} ± ${pr.w / 2} Hz`, () => {
          const s = pacSignals(sim.x, SFREQ, phaseBand(pr.fp), ampBand(pr.fa, pr.w), EDGE);
          pr.phase_idx.forEach((i, k) => {
            expect(Math.abs(s.phase[i] - pr.phase[k])).toBeLessThan(1e-7);
            expect(Math.abs(s.amp[i] - pr.amp[k])).toBeLessThan(1e-9);
            expect(Math.abs(s.ampPhase[i] - pr.amp_phase[k])).toBeLessThan(1e-6);
          });
          expect(rel(s.amp.reduce((a, v) => a + v, 0), pr.amp_sum)).toBeLessThan(1e-9);
          const p = preparePac(s);
          for (const e of PAC_ESTIMATORS) expect(rel(pacValue(p, e), pr.est[e])).toBeLessThan(1e-6);
          if (pr.surrogates) {
            const sh = surrogateShifts(p.n, pr.surrogates.n, pr.surrogates.min_shift, pr.surrogates.seed);
            expect(Array.from(sh.slice(0, 5))).toEqual(pr.surrogates.shifts_head);
            for (const e of PAC_ESTIMATORS) {
              const st = pacStat(p, e, sh);
              const r = pr.surrogates.stats[e];
              expect(rel(st.surrMean, r.mean)).toBeLessThan(1e-6);
              expect(rel(st.surrSd, r.sd)).toBeLessThan(1e-5);
              expect(Math.abs(st.z - r.z)).toBeLessThan(1e-4);
              expect(st.p).toBeCloseTo(r.p, 10);
            }
          }
        });
      }
      it('comodulogram of the modulation index', () => {
        const m = comodulogram(sim.x, SFREQ, c.comod.pf, c.comod.af, () => c.comod.width, EDGE, 'mi');
        c.comod.mi.forEach((row, i) => row.forEach((v, j) => expect(rel(m[i][j], v)).toBeLessThan(1e-6)));
      });
    });
  }
});
