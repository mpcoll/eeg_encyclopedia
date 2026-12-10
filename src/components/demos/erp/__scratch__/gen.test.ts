import { test } from 'vitest';
import { writeFileSync } from 'node:fs';
import { arenaCode, classicCode, jackknifeCode, realCode } from '../code/compareErp';
const D = '/tmp/claude-0/s/893837794733/scratchpad/qa/compare-erp-measures/py/';
test('gen', () => {
  writeFileSync(D + 'arena_default.py', arenaCode({ R: 300, nTrials: 20, noise: 15, jitterMs: 0, slow: 0, win: { t0: 0.3, t1: 0.6 }, lowpass: false }));
  writeFileSync(D + 'arena_lp_jit_slow.py', arenaCode({ R: 300, nTrials: 20, noise: 15, jitterMs: 40, slow: 4, win: { t0: 0.35, t1: 0.45 }, lowpass: true }));
  writeFileSync(D + 'classic_default.py', classicCode({ R: 200, nTrials: 30, noiseLevels: [0, 5, 10, 15, 20, 25, 30, 35, 40], win: { t0: 0.3, t1: 0.6 }, lowpass: false }));
  writeFileSync(D + 'jack_default.py', jackknifeCode({ nExp: 200, nSubjects: 16, nTrials: 30, noise: 15, deltaMs: 20, subjLatSdMs: 30 }));
  writeFileSync(D + 'jack_null.py', jackknifeCode({ nExp: 200, nSubjects: 16, nTrials: 30, noise: 15, deltaMs: 0, subjLatSdMs: 30 }));
  const S = [1, 2, 3, 4, 5, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34, 36, 37, 38, 39];
  writeFileSync(D + 'real_default.py', realCode({ subjects: S, nRare: null, lowpass: false, nBoot: 100, nSplits: 50, nShuffles: 20 }));
  writeFileSync(D + 'real_8_lp.py', realCode({ subjects: S, nRare: 8, lowpass: true, nBoot: 100, nSplits: 50, nShuffles: 20 }));
});
