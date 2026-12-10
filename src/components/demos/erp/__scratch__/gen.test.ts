import { test } from 'vitest';
import { writeFileSync } from 'node:fs';
import { arenaCode, classicCode, jackknifeCode } from '../code/compareErp';
const D = '/tmp/claude-0/s/893837794733/scratchpad/qa/compare-erp-measures/py/';
test('gen', () => {
  writeFileSync(D + 'arena_default.py', arenaCode({ R: 300, nTrials: 20, noise: 15, jitterMs: 0, slow: 0, win: { t0: 0.3, t1: 0.6 }, lowpass: false }));
  writeFileSync(D + 'arena_lp_jit_slow.py', arenaCode({ R: 300, nTrials: 20, noise: 15, jitterMs: 40, slow: 4, win: { t0: 0.35, t1: 0.45 }, lowpass: true }));
  writeFileSync(D + 'classic_default.py', classicCode({ R: 200, nTrials: 30, noiseLevels: [0, 5, 10, 15, 20, 25, 30, 35, 40], win: { t0: 0.3, t1: 0.6 }, lowpass: false }));
  writeFileSync(D + 'jack_default.py', jackknifeCode({ nExp: 200, nSubjects: 16, nTrials: 30, noise: 15, deltaMs: 20, subjLatSdMs: 30 }));
  writeFileSync(D + 'jack_null.py', jackknifeCode({ nExp: 200, nSubjects: 16, nTrials: 30, noise: 15, deltaMs: 0, subjLatSdMs: 30 }));
});
