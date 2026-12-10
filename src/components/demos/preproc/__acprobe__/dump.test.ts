import { test } from 'vitest';
import { writeFileSync } from 'node:fs';
import * as C from '../code/artifactCorrection';
test('dump', () => {
  const out: Record<string, string> = {
    threshold_ptp: C.thresholdCode({ test: 'ptp', threshold: 100, withEog: true, blinkOnset: true }),
    threshold_step: C.thresholdCode({ test: 'step', threshold: 50, withEog: false, blinkOnset: false }),
    threshold_abs: C.thresholdCode({ test: 'abs', threshold: 100, withEog: true, blinkOnset: false }),
    regression_bip: C.regressionCode({ veog: 'bipolar', withHeog: true }),
    regression_low: C.regressionCode({ veog: 'lower', withHeog: false }),
    gratton: C.grattonCode({ leak: 0.5, blinkRate: 2, stimBlinks: 0.1, saccadeRate: 6 }),
    asr: C.asrCode(5),
    arena: C.arenaCode({ leak: 0.3, rejectUv: 100, icaThresh: 0.5, asrCutoff: 5 }),
    plochl: C.plochlCode({ blinkRate: 12, saccadeRate: 6, stimBlinks: 0, muscleRate: 0, withHeog: false }),
    real: C.realCompareCode({ rejectUv: 100, asrCutoff: 20 }),
  };
  writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/ac/snips.json', JSON.stringify(out));
});
