/**
 * The browser decoder on the shipped trials reproduces the precomputed group results (MNE +
 * scikit-learn in data/scripts/make_decoding_data.py) for the live participants.
 */
import { readFileSync } from 'node:fs';
import { describe, expect, test } from 'vitest';
import { decodeDecodingGroup, decodeN170Live } from '../mvDecoding';
import { generalizationScores, makeLda, slidingScores, stratifiedKFold, withScaler } from '../../dsp/decoding';

function pair(name: string) {
  const meta = JSON.parse(readFileSync(`public/data/${name}.json`, 'utf8'));
  const b = readFileSync(`public/data/${name}.bin`);
  return [meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)] as const;
}

describe('mv_n170_live reproduces mv_group', () => {
  const live = decodeN170Live(...pair('mv_n170_live'));
  const group = decodeDecodingGroup(...pair('mv_group'));
  test('layout', () => {
    expect(live.subjects.length).toBe(2);
    expect(group.N170.subjects.length).toBe(37);
    expect(group.P3.subjects.length).toBe(34);
    expect(live.channels.length).toBe(28);
    expect(group.N170.patterns!.length).toBe(group.N170.nTimes * 28);
  });
  for (const k of [0, 1]) {
    test(`participant ${k}: sliding AUC and generalization within the uint16 resolution`, () => {
      const s = live.subjects[k];
      const gi = group.N170.subjects.indexOf(s.subject);
      expect(gi).toBeGreaterThanOrEqual(0);
      const folds = stratifiedKFold(s.y, 5, { shuffle: true, seed: s.subject });
      const clf = withScaler(makeLda({ shrinkage: 'auto' }));
      const auc = slidingScores(s.ep, s.y, clf, folds);
      const gen = generalizationScores(s.ep, s.y, clf, folds);
      let e1 = 0;
      let e2 = 0;
      auc.forEach((v, t) => (e1 = Math.max(e1, Math.abs(v - group.N170.sliding[gi][t]))));
      gen.forEach((v, t) => (e2 = Math.max(e2, Math.abs(v - group.N170.gen[gi][t]))));
      expect(e1).toBeLessThan(1e-4);
      expect(e2).toBeLessThan(1e-4);
    });
  }
});
