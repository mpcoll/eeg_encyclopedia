import { it } from 'vitest';
import { simulateHagemann, corr, HG_SCHEMES } from '../rfHagemann';
it('hg2', () => {
  for (const [fr, cr] of [[0.5, 1], [0.05, 0.1], [1, 1]]) {
    const r = simulateHagemann({ frontalRatio: fr, centralRatio: cr, nSubjects: 40, seed: 1 });
    const m: string[] = [];
    for (let i = 0; i < 4; i++) for (let j = 0; j < i; j++) m.push(corr(r.frontal[HG_SCHEMES[i]], r.frontal[HG_SCHEMES[j]]).toFixed(2));
    console.log('HG', fr, cr, m.join(' '), 'truth', HG_SCHEMES.map((s) => corr(r.frontal[s], r.trueFrontal).toFixed(2)).join(' '));
  }
});
