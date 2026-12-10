import { it } from 'vitest';
import { jackknifePower } from '../../../components/demos/erp/emJackknife';
import { gaussian, rng } from '../random';
it('power', { timeout: 300000 }, () => {
  for (const [nSubj, nTrials, noiseSd, shift] of [[16, 20, 20, 0.03], [16, 30, 20, 0.03], [16, 20, 15, 0.03], [12, 30, 20, 0.03], [16, 20, 20, 0]] as const) {
    for (const measure of ['fpl', 'fal'] as const) {
      const r = jackknifePower({ nSubj, nTrials, noiseSd, shift, latSd: 0.03, measure }, 300, gaussian(rng(7001)));
      console.warn(nSubj, nTrials, noiseSd, shift, measure, JSON.stringify(r));
    }
  }
});
