import { it } from 'vitest';
import { simulateHagemann, corr, HG_SCHEMES } from '../rfHagemann';
it('hg', () => {
  for (const cr of [0.3, 0.6, 1]) for (const fr of [0.05, 0.1, 0.2]) {
    const r = simulateHagemann({ frontalRatio: fr, centralRatio: cr, nSubjects: 40, seed: 1 });
    const pairs: string[] = [];
    for (const site of ['frontal', 'posterior'] as const) {
      const m: string[] = [];
      for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) m.push(corr(r[site][HG_SCHEMES[i]], r[site][HG_SCHEMES[j]]).toFixed(2));
      const tv = HG_SCHEMES.map(s => corr(r[site][s], site === 'frontal' ? r.trueFrontal : r.truePosterior).toFixed(2));
      pairs.push(`${site} [${m.join(' ')}] truth[${tv.join(' ')}]`);
    }
    console.log(cr, fr, pairs.join(' | '));
  }
});
