import { test } from 'vitest';
import { writeFileSync, mkdirSync } from 'node:fs';
import { infinityCode, n170ClassicCode, explorerCode, realArenaCode } from '../code/referencing';
const D = '/tmp/claude-0/s/893837794733/scratchpad/rfpy';
test('gen', () => {
  mkdirSync(D, { recursive: true });
  writeFileSync(`${D}/inf_post64.py`, infinityCode({ scenario: 'posterior', set: '64', scheme: 'average', restModel: 'right' }));
  writeFileSync(`${D}/inf_temp19w.py`, infinityCode({ scenario: 'temporal', set: '19', scheme: 'rest', restModel: 'wrong' }));
  writeFileSync(`${D}/inf_n170_32.py`, infinityCode({ scenario: 'n170', set: '32', scheme: 'rest', restModel: 'right' }));
  writeFileSync(`${D}/n170classic.py`, n170ClassicCode());
  writeFileSync(`${D}/explorer.py`, explorerCode('csd', 130));
  writeFileSync(`${D}/arena_p3.py`, realArenaCode({ paradigm: 'P3', subjects: [1, 2, 3], channel: 'Pz', window: [300, 600], lateral: false }));
  writeFileSync(`${D}/arena_n2pc.py`, realArenaCode({ paradigm: 'N2pc', subjects: [1, 2, 3], channel: 'PO7/PO8', window: [200, 275], lateral: true }));
});
import { connectivityCode } from '../code/referencing';
test('gen2', () => {
  writeFileSync(`${D}/conn_cz_O1.py`, connectivityCode('cz', 'O1'));
});
import { arenaCode, hagemannCode } from '../code/referencing';
test('gen3', () => {
  writeFileSync(`${D}/arena_post64.py`, arenaCode({ scenario: 'posterior', set: '64' }));
  writeFileSync(`${D}/arena_temp32.py`, arenaCode({ scenario: 'temporal', set: '32' }));
  writeFileSync(`${D}/hagemann.py`, hagemannCode({ frontalRatio: 0.05, centralRatio: 1, nSubjects: 40, seed: 1 }));
});
import { rawBadCode } from '../code/referencing';
test('gen4', () => {
  writeFileSync(`${D}/raw_keep_avg.py`, rawBadCode({ ref: 'average', bad: 'keep' }));
  writeFileSync(`${D}/raw_interp_avg.py`, rawBadCode({ ref: 'average', bad: 'interpolate' }));
  writeFileSync(`${D}/raw_drop_csd.py`, rawBadCode({ ref: 'csd', bad: 'drop' }));
  writeFileSync(`${D}/raw_keep_none.py`, rawBadCode({ ref: 'none', bad: 'keep' }));
});
