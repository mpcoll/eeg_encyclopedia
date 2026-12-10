import { test } from 'vitest';
import { rng, gaussian } from '../../../../lib/dsp/random';
import { CMP_TIMES, expectedAverage, simulateAverage, type CmpSimParams } from '../cmpSim';
import { MEASURES, mean, sd, finite } from '../cmpMeasures';

test('proto', () => {
  const randn = gaussian(rng(1));
  for (const [noise, N, jit, slow, lp, t0, t1] of [[15, 30, 0, 0, 0, .3, .6], [15, 10, 0, 0, 0,.3,.6], [15, 30, 0.04, 0, 0,.3,.6], [15, 30, 0, 4, 0,.3,.6],[15, 30, 0, 4, 0,.35,.45], [15, 30, 0, 0, 20,.3,.6], [15,30,0,0,0,.2,.8]] as number[][]) {
    const p: CmpSimParams = { amp: 10, lat: 0.4, width: 0.07, slow, jitter: jit, nTrials: N, noise, lowpass: lp };
    const w = { t0, t1 };
    const ref = expectedAverage(p);
    const ms = Object.values(MEASURES);
    const vals = ms.map(() => [] as number[]);
    for (let r = 0; r < 400; r++) {
      const y = simulateAverage(p, randn);
      ms.forEach((m, j) => vals[j].push(m.f(y, CMP_TIMES, w)));
    }
    console.log(`noise ${noise} N ${N} jit ${jit} slow ${slow} lp ${lp} win ${t0}-${t1}`);
    ms.forEach((m, j) => {
      const nf = m.f(ref, CMP_TIMES, w);
      const v = finite(vals[j]);
      console.log(`  ${m.id.padEnd(9)} nf ${nf.toFixed(2).padStart(8)} bias ${(mean(v) - nf).toFixed(2).padStart(7)} sd ${sd(v).toFixed(2).padStart(7)} nan ${400 - v.length}`);
    });
  }
});
