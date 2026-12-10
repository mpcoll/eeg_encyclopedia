import { writeFileSync } from 'node:fs';
import { it } from 'vitest';
import { checkCode, fiducialCode } from '../../../components/demos/design/code/digitization';
const D = '/tmp/claude-0/s/893837794733/scratchpad/dr/K/panels/';
it('dump', () => {
  writeFileSync(D + 'fid1.py', fiducialCode({ d: 15, dir: 'down', ears: 'left', fit: 'icp', hspNoise: 1, seed: 1 }));
  writeFileSync(D + 'fid2.py', fiducialCode({ d: 15, dir: 'down', ears: 'left', fit: 'fid', hspNoise: 1, seed: 1 }));
  writeFileSync(D + 'chk1.py', checkCode({ scenario: 'moved', threshold: 12, seed: 2 }));
  writeFileSync(D + 'chk2.py', checkCode({ scenario: 'double', threshold: 12, seed: 2 }));
});
