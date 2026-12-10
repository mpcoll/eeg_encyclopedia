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
