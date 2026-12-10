import { test } from 'vitest';
import { writeFileSync } from 'node:fs';
import { agGalleryCode, agMixerCode, agParalysisCode } from '../code/artifactGallery';
import { bcBridgeCode, bcDetectorCode, bcInterpCode, bcPrepCode } from '../code/badChannels';
const D = '/tmp/claude-0/s/893837794733/scratchpad/bcsnip/';
test('dump', () => {
  writeFileSync(D + 'ag_mixer.py', agMixerCode({ on: ['blink', 'muscle', 'line'], line: 60, channel: 'T7' }));
  writeFileSync(D + 'ag_mixer_all.py', agMixerCode({ on: ['blink', 'saccade', 'muscle', 'ecg', 'line', 'drift', 'pop'], line: 50, channel: 'Fp1' }));
  writeFileSync(D + 'ag_paralysis.py', agParalysisCode({ site: 'T7', gain: 6 }));
  writeFileSync(D + 'ag_paralysis_cz.py', agParalysisCode({ site: 'Cz', gain: 2 }));
  for (const id of ['blink', 'hsaccade', 'muscle', 'line_noise', 'drift', 'pop', 'movement', 'electrode_failure'])
    writeFileSync(D + `ag_gallery_${id}.py`, agGalleryCode({ id, ref: id === 'muscle' ? 'average' : 'p9p10', hp: id !== 'drift' }));
  writeFileSync(D + 'bc_detector.py', bcDetectorCode({ subject: 31, ref: 'p9p10', deviation: 5, hf: 5, corr: 0.4, ransac: true }));
  writeFileSync(D + 'bc_detector_avg13.py', bcDetectorCode({ subject: 13, ref: 'average', deviation: 5, hf: 5, corr: 0.4, ransac: false }));
  writeFileSync(D + 'bc_detector_none.py', bcDetectorCode({ subject: 31, ref: 'none', deviation: 4, hf: 6, corr: 0.35, ransac: false }));
  writeFileSync(D + 'bc_interp.py', bcInterpCode({ target: 'C3', k: 0 }));
  writeFileSync(D + 'bc_interp_k3.py', bcInterpCode({ target: 'Cz', k: 3 }));
  writeFileSync(D + 'bc_bridge.py', bcBridgeCode({ pair: ['FC3', 'C3'], mix: 0.9 }));
  writeFileSync(D + 'bc_bridge0.py', bcBridgeCode({ pair: ['Cz', 'CPz'], mix: 0 }));
  writeFileSync(D + 'bc_prep.py', bcPrepCode({ extra: null, amp: 100, authors: false }));
  writeFileSync(D + 'bc_prep_auth_pz.py', bcPrepCode({ extra: 'Pz', amp: 100, authors: true }));
});
