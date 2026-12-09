import { test } from 'vitest';
import { writeFileSync } from 'node:fs';
import { builderCode, explorerCode, classicCode } from '../../../components/demos/spectral/code/aperiodic';

const D = '/tmp/claude-0/s/893837794733/scratchpad/forks/ap/snips/';
const BASE = { exponent: 1.4, offset: 2.0, expSd: 0.2, offSd: 0.15, alphaH: 0.6, noise: 0.05 };
test('dump', () => {
  const ref = { offset: 2, exponent: 1.5, kneeHz: 0, cf: 10, height: 0.6, bw: 2 };
  writeFileSync(D + 'builder_default.py', builderCode(ref, { ...ref, exponent: 1.1 }));
  writeFileSync(D + 'builder_knee.py', builderCode(ref, { offset: 2.5, exponent: 2, kneeHz: 8, cf: 11, height: 0.8, bw: 3 }));
  const fs = { widthLo: 1, widthHi: 8, maxNPeaks: 6, minPeakHeight: 0.1, peakThreshold: 2, aperiodicMode: 'fixed' as const };
  writeFileSync(D + 'explorer_default.py', explorerCode({ ...fs, subject: 1, channel: 'O1', condition: 'closed', fmin: 2, fmax: 40 }));
  writeFileSync(D + 'explorer_knee.py', explorerCode({ widthLo: 0.5, widthHi: 12, maxNPeaks: null, minPeakHeight: 0, peakThreshold: 1.5, aperiodicMode: 'knee', subject: 7, channel: 'Cz', condition: 'open', fmin: 1, fmax: 70 }));
  writeFileSync(D + 'classic_default.py', classicCode({ n: 20, dExp: 0.3, dAlpha: 0, pivot: 20, seed: 1, estimator: 'specparam' }, BASE));
  writeFileSync(D + 'classic_line.py', classicCode({ n: 10, dExp: 0.5, dAlpha: -0.2, pivot: 20, seed: 3, estimator: 'line' }, BASE));
});
