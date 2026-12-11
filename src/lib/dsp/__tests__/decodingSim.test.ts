import { describe, expect, test } from 'vitest';
import { generalizationScores, makeLda, stratifiedKFold, withScaler } from '../decoding';
import { simulateTg, type TgScenario } from '../decodingSim';

function tg(scenario: TgScenario, jitterMs = 0) {
  const { ep, y, timesMs } = simulateTg({ scenario, jitterMs, seed: 3 });
  const G = generalizationScores(ep, y, withScaler(makeLda()), stratifiedKFold(y, 5, { shuffle: true, seed: 1 }));
  const T = ep.nTimes;
  const at = (train: number, test: number) => G[timesMs.indexOf(train) * T + timesMs.indexOf(test)];
  return { at };
}

describe('temporal-generalization archetypes', () => {
  test('sustained code generalizes, chain does not; both decode on the diagonal', () => {
    const s = tg('sustained');
    const c = tg('chain');
    expect(s.at(200, 200)).toBeGreaterThan(0.75);
    expect(c.at(200, 200)).toBeGreaterThan(0.75);
    expect(s.at(200, 500)).toBeGreaterThan(0.75);
    expect(Math.abs(c.at(200, 500) - 0.5)).toBeLessThan(0.12);
  });
  test('reversal gives below-chance off-diagonal scores; reactivation gives an off-diagonal island', () => {
    expect(tg('reversal').at(200, 400)).toBeLessThan(0.3);
    const r = tg('reactivation');
    expect(r.at(160, 460)).toBeGreaterThan(0.7);
    expect(Math.abs(r.at(160, 300) - 0.5)).toBeLessThan(0.15);
  });
  test('baseline is at chance', () => {
    expect(Math.abs(tg('sustained').at(-60, -60) - 0.5)).toBeLessThan(0.15);
  });
});
