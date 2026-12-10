import { it } from 'vitest';
import { writeFileSync } from 'fs';
import { baselineSimCode } from '../code/epochingBaseline';
import { simulateEpochs, baselineEstimates } from '../ebSim';
it('eb', () => {
  const out: string[] = [];
  const cases: any[] = [['ends', -3, 0, [-0.2, 0]], ['persists', -3, 0, [-0.2, 0]], ['ends', -3, 0, [-0.6, -0.5]], ['ends', 0, 0, [-0.02, 0]], ['ends', 0, 0, [-0.2, 0]]];
  cases.forEach(([kind, amp, effect, base], j) => {
    writeFileSync(`/tmp/claude-0/s/893837794733/scratchpad/po/eb_${j}.py`, baselineSimCode({ kind, amp, effect, base }));
    for (const seed of [1, 2, 3]) {
      const e = baselineEstimates(simulateEpochs(kind, amp, effect, base, seed));
      out.push([j, seed, e.none.diff.toFixed(2), e.none.se.toFixed(2), e.sub.diff.toFixed(2), e.sub.se.toFixed(2), e.reg.effect.toFixed(2), e.reg.slope.toFixed(2), e.sdNone.toFixed(1), e.sdSub.toFixed(1)].join(' '));
    }
  });
  writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/po/ts_eb.txt', out.join('\n'));
});
