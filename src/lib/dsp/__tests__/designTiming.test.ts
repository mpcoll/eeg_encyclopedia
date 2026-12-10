import { describe, expect, it } from 'vitest';
import { findEvents, sampleStim, type CodeSpec } from '../triggers';
import { detectOnsets, simulateDelays, averageWithDelays, peakIn, meanSd, visualErp } from '../displayTiming';
import { powerGrid, rtSplit } from '../designPower';
import fx from './fixtures/design_timing.json';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

describe('find_events port matches MNE-Python', () => {
  it(`all ${fx.find_events.length} cases`, () => {
    for (const c of fx.find_events) {
      const codes = c.codes as CodeSpec[];
      const { stim } = sampleStim(codes, c.fs, c.n, c.phase);
      expect(Array.from(stim)).toEqual(c.stim);
      const r = findEvents(stim, c.fs, { consecutive: c.consecutive as 'increasing' | boolean, minDuration: c.min_duration, shortestEvent: c.shortest_event });
      if (c.error) {
        expect(r.error).toBe(c.error);
      } else {
        expect(r.error).toBeNull();
        expect(r.events).toEqual(c.events);
      }
    }
  });
});

describe('onset detection matches NumPy', () => {
  it('threshold crossings with a refractory period', () => {
    for (const c of fx.onsets.cases) expect(detectOnsets(fx.onsets.x, c.thr, c.refractory)).toEqual(c.onsets);
  });
});

describe('display delays', () => {
  const base = { refreshHz: 60, displayLagMs: 4, position: 0, triggerJitterMs: 0, extraFrame: false, dropProb: 0 };
  it('trigger after the flip: constant delay', () => {
    const d = simulateDelays({ ...base, trigger: 'afterFlip' }, 500, 1);
    const s = meanSd(d);
    expect(s.mean).toBeCloseTo(4, 10);
    expect(s.sd).toBeLessThan(1e-9);
  });
  it('trigger before the flip: uniform over one frame', () => {
    const d = simulateDelays({ ...base, trigger: 'beforeFlip' }, 20000, 2);
    const s = meanSd(d);
    expect(s.mean).toBeCloseTo(4 + 1000 / 60 / 2, 0);
    expect(s.sd).toBeCloseTo(1000 / 60 / Math.sqrt(12), 0);
  });
  it('a constant delay shifts the average without changing it', () => {
    const t = Array.from({ length: 401 }, (_, i) => i);
    const avg = averageWithDelays(t, [10, 10, 10]);
    const p = peakIn(t, avg, 50, 150);
    expect(p.lat).toBe(110);
    expect(p.amp).toBeCloseTo(visualErp(100), 10);
    const back = averageWithDelays(t, [10, 10, 10], 10);
    expect(peakIn(t, back, 50, 150).lat).toBe(100);
  });
});

describe('RT split of ERP CORE P3 trials matches NumPy', () => {
  const meta = JSON.parse(readFileSync(resolve(__dirname, '../../../../public/data/erpcore_p3_trials.json'), 'utf8'));
  const buf = readFileSync(resolve(__dirname, '../../../../public/data/erpcore_p3_trials.bin')) as unknown as Uint8Array;
  const ints = new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2);
  const nT = meta.n_times;
  const times = Float64Array.from({ length: nT }, (_, i) => meta.tmin + i / meta.sfreq);
  let o = 0;
  const subjects = meta.subjects.map((s: Record<string, { n: number; flagged: number[]; rt_ms: (number | null)[] }>) => {
    const rec: Record<string, { trials: Float64Array[]; flagged: boolean[]; rt: (number | null)[] }> = {};
    for (const c of meta.conditions as string[]) {
      const info = s[c];
      rec[c] = {
        trials: Array.from({ length: info.n }, () => {
          const x = new Float64Array(nT);
          for (let i = 0; i < nT; i++) x[i] = ints[o + i] * meta.scale_uv;
          o += nT;
          return x;
        }),
        flagged: info.flagged.map((f) => f === 1),
        rt: info.rt_ms,
      };
    }
    return rec;
  });
  it('fast and slow halves, stimulus- and response-locked', () => {
    for (const c of fx.rt_split.cases) {
      const s = subjects[c.subject_index].rare;
      const r = rtSplit({ trials: s.trials, rt: s.rt, exclude: s.flagged }, times, fx.rt_split.resp_window as [number, number]);
      expect(r.nPerHalf).toBe(c.n_per_half);
      expect(r.rtFast).toBeCloseTo(c.rt_fast, 9);
      expect(r.rtSlow).toBeCloseTo(c.rt_slow, 9);
      const md = (a: ArrayLike<number>, b: number[]) => Math.max(...b.map((v, i) => Math.abs(v - a[i])));
      expect(md(r.fastStim, c.fast_stim)).toBeLessThan(1e-9);
      expect(md(r.slowStim, c.slow_stim)).toBeLessThan(1e-9);
      expect(md(r.fastResp, c.fast_resp)).toBeLessThan(1e-9);
      expect(md(r.slowResp, c.slow_resp)).toBeLessThan(1e-9);
    }
  });
});

describe('power simulation', () => {
  it('no effect gives about 5% significant results; a large effect gives ~100%', () => {
    const g = (seed: number) => {
      let a = seed;
      return () => ((a = (a * 16807) % 2147483647) / 2147483647) * 2 - 1;
    };
    const r = g(7);
    const scores = Array.from({ length: 30 }, () => Array.from({ length: 100 }, () => 10 * r()));
    const p0 = powerGrid(scores, { delta: 0, sdEffect: 0, nParticipants: [20], nTrials: [20], nSims: 2000, seed: 1 });
    expect(p0[0][0]).toBeGreaterThan(0.035);
    expect(p0[0][0]).toBeLessThan(0.065);
    const p1 = powerGrid(scores, { delta: 5, sdEffect: 0, nParticipants: [20], nTrials: [40], nSims: 300, seed: 1 });
    expect(p1[0][0]).toBeGreaterThan(0.99);
  });
});
