import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import { join } from 'node:path';
import { AUTHORS_SPEC, MV_KEYS, runMultiverse, type MvChoiceKey } from '../multiverse';
import { allowedPaths, centerScores, flexFpr, signFlips } from '../planFlex';
import { rng } from '../random';
import { loadN170Averages } from './statsZShared';

const fx = JSON.parse(fs.readFileSync(join(__dirname, 'fixtures', 'plan_flex.json'), 'utf8')) as {
  n: number;
  first_draws_seed11: number[];
  centered_first_spec: number[];
  cases: { open: string[]; n_paths: number; fpr: number; fpr_single: number; mean_hits: number; n_sim: number; seed: number }[];
};

describe('plan flexibility on null N170 data, against numpy and scipy', () => {
  const d = loadN170Averages();
  const res = runMultiverse({ times: d.times, sfreq: d.meta.sfreq, channels: d.meta.channels, data: d.data }, 'category', d.meta.subjects.map((_, i) => i));
  const cs = centerScores(res);

  it('uses the same random numbers as the Python port of mulberry32', () => {
    const r = rng(11);
    fx.first_draws_seed11.forEach((v) => expect(r()).toBe(v));
  });

  it('centres the scores of each specification', () => {
    expect(cs.n).toBe(fx.n);
    cs.c[0].forEach((v, i) => expect(v).toBeCloseTo(fx.centered_first_spec[i], 4));
    for (const x of cs.c) expect(Math.abs(x.reduce((a, b) => a + b, 0))).toBeLessThan(1e-9);
  });

  for (const c of fx.cases) {
    it(`matches the false-positive rate with ${c.open.length ? c.open.join(', ') : 'nothing'} open`, () => {
      const paths = allowedPaths(res, new Set(c.open as MvChoiceKey[]), AUTHORS_SPEC);
      expect(paths.length).toBe(c.n_paths);
      const r = flexFpr(cs, paths, signFlips(c.n_sim, cs.n, c.seed));
      // Scores agree with MNE to ~1e-4 µV, so at most a draw or two can fall on the other side of the threshold.
      expect(Math.abs(r.fpr - c.fpr)).toBeLessThanOrEqual(2 / c.n_sim);
      expect(Math.abs(r.fprSingle - c.fpr_single)).toBeLessThanOrEqual(2 / c.n_sim);
      expect(r.meanHits).toBeCloseTo(c.mean_hits, 1);
    });
  }

  it('puts the plan’s own path first and counts paths as the product of the open options', () => {
    const open = new Set<MvChoiceKey>(['site', 'measure']);
    const p = allowedPaths(res, open, AUTHORS_SPEC);
    expect(p.length).toBe(12);
    expect(MV_KEYS.every((k) => res[p[0]][k] === AUTHORS_SPEC[k])).toBe(true);
  });
});
