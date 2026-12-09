import { describe, expect, it } from 'vitest';
import { dpss } from '../dpss';
import { dpssFast } from '../dpssFast';

describe('dpssFast', () => {
  it('gives the same tapers and concentrations as dpss', () => {
    for (const [M, NW, K, sym] of [[300, 3, 5, false], [257, 2.5, 4, true], [1000, 8, 15, false]] as const) {
      const a = dpss(M, NW, K, sym);
      const b = dpssFast(M, NW, K, sym);
      expect(b.tapers.length).toBe(K);
      a.tapers.forEach((t, k) => {
        let err = 0;
        t.forEach((v, i) => (err = Math.max(err, Math.abs(v - b.tapers[k][i]))));
        expect(err).toBeLessThan(1e-12);
        expect(Math.abs(a.ratios[k] - b.ratios[k])).toBeLessThan(1e-10);
      });
    }
  });
});
