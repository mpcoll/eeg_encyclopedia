import { describe, expect, it } from 'vitest';
import { rng } from '../random';
import { criticalD, designErrors, simulateStudy } from '../smallStudies';
import { fx } from './statsZShared';

describe('design analysis against numerical integration', () => {
  for (const r of fx.small.design) {
    it(`D = ${r.D}, s = ${r.s.toFixed(3)}`, () => {
      const e = designErrors(r.D, r.s);
      expect(e.power).toBeCloseTo(r.power, 6);
      expect(e.typeS).toBeCloseTo(r.typeS, 6);
      expect(e.typeM).toBeCloseTo(r.typeM, 5);
    });
  }
  for (const c of fx.small.critical_d) it(`critical d, n = ${c.n}`, () => expect(criticalD(c.n)).toBeCloseTo(c.d, 5));
});

describe('simulated studies', () => {
  it('significant small studies exaggerate the effect as predicted', () => {
    const rand = rng(11);
    const n = 20;
    const D = 0.3;
    const sig: number[] = [];
    let count = 0;
    const N = 20000;
    for (let k = 0; k < N; k++) {
      const s = simulateStudy(n, D, 1, rand);
      if (s.p < 0.05) {
        count++;
        sig.push(Math.abs(s.d));
      }
    }
    const pred = designErrors(D, Math.sqrt(2 / n));
    expect(count / N).toBeGreaterThan(pred.power - 0.03);
    expect(count / N).toBeLessThan(pred.power + 0.03);
    const ratio = sig.reduce((a, b) => a + b, 0) / sig.length / D;
    expect(Math.abs(ratio - pred.typeM) / pred.typeM).toBeLessThan(0.1);
  });
});
