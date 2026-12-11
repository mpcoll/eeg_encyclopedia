import { describe, expect, it } from 'vitest';
import { runMultiverse, specKey } from '../multiverse';
import { fx, loadN170Averages } from './statsZShared';

describe('N170 multiverse against numpy, scipy and MNE', () => {
  const d = loadN170Averages();
  const input = { times: d.times, sfreq: d.meta.sfreq, channels: d.meta.channels, data: d.data };
  const all = d.meta.subjects.map((_, i) => i);
  for (const effect of ['category', 'lateral'] as const) {
    it(`matches every specification (${effect})`, () => {
      const res = runMultiverse(input, effect, all);
      const ref = fx.multiverse[effect];
      expect(res.length).toBe(576);
      expect(Object.keys(ref).length).toBe(576);
      for (const r of res) {
        const [dz, t, p, s0] = ref[specKey(r)];
        expect(r.dz).toBeCloseTo(dz, 4);
        expect(r.t).toBeCloseTo(t, 3);
        expect(Math.abs(r.p - p)).toBeLessThan(1e-6 + 1e-4 * p);
        expect(r.scores[0]).toBeCloseTo(s0, 4);
      }
    });
  }
  it("reproduces the authors' N170 mean amplitudes (PO8, 110–150 ms)", () => {
    const res = runMultiverse(input, 'category', all);
    const a = res.find((r) => specKey(r) === 'average|none|200|PO8|110-150|mean')!;
    a.scores.forEach((s, i) => expect(Math.abs(s - fx.authors_mean_amp_diff[i])).toBeLessThan(0.002));
  });
});
