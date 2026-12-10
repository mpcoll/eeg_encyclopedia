import { it } from 'vitest';
import { writeFileSync } from 'fs';
import { overlapAverages } from '../EBClassicOverlap';
import { overlapCode } from '../code/epochingBaseline';
it('ov', () => {
  const out: string[] = [];
  const cases: [number, number, boolean][] = [[0.5, 0.7, true], [0.5, 0.7, false], [0.5, 0.5, true], [0.3, 0.9, true], [1.0, 1.2, true], [0.8, 1.4, true]];
  cases.forEach(([a, b, base], j) => {
    out.push([j, a, b, base, overlapAverages(a, b, base).dWin.toFixed(3), overlapAverages(a, b, base).baseOverlap.toFixed(3)].join(' '));
    writeFileSync(`/tmp/claude-0/s/893837794733/scratchpad/po/ov_${j}.py`, overlapCode({ soaMin: a, soaMax: b, base }).replace(/^mne.viz.*$/m, ''));
  });
  writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/po/ts_ov.txt', out.join('\n'));
});
