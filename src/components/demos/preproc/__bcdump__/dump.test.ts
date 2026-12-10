import { test } from 'vitest';
import { writeFileSync } from 'node:fs';
import { agMixerCode, agParalysisCode } from '../code/artifactGallery';
const D = '/tmp/claude-0/s/893837794733/scratchpad/bcsnip/';
test('dump', () => {
  writeFileSync(D + 'ag_mixer.py', agMixerCode({ on: ['blink', 'muscle', 'line'], line: 60, channel: 'T7' }));
  writeFileSync(D + 'ag_mixer_all.py', agMixerCode({ on: ['blink', 'saccade', 'muscle', 'ecg', 'line', 'drift', 'pop'], line: 50, channel: 'Fp1' }));
  writeFileSync(D + 'ag_paralysis.py', agParalysisCode({ site: 'T7', gain: 6 }));
  writeFileSync(D + 'ag_paralysis_cz.py', agParalysisCode({ site: 'Cz', gain: 2 }));
});
