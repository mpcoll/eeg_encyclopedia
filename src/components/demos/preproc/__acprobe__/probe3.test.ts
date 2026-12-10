import { it } from 'vitest';
import { simulate, DEFAULT_SIM, rms } from '../acSim';
import { cleanCalibration } from '../caStrategies';
import { asrCalibrate, asrProcess } from '../../../../lib/dsp/artifactCorrection';
it('asr', () => {
  const sim = simulate(DEFAULT_SIM);
  const cal = cleanCalibration(sim.eeg, sim.sfreq);
  const calMaskFrac = 0; 
  console.log('cal sec', cal.seconds);
  for (const k of [2, 3, 5, 10, 20, 40]) {
    const st = asrCalibrate(cal.data, sim.sfreq, k);
    const r = asrProcess(sim.eeg, sim.sfreq, st);
    let res = 0, dist = 0;
    r.Y.forEach((row, c) => { const d = row.map((v, t) => v - sim.truth[c][t]); res += rms(d, sim.artifactMask, 1); dist += rms(d, sim.artifactMask, 0); });
    const iFp1 = 0; const art = sim.eeg[0].map((v,t)=>v-sim.truth[0][t]);
    console.log('k', k, 'frac', r.fractionModified.toFixed(2), 'resid', (res/19).toFixed(2), 'dist', (dist/19).toFixed(2), 'maxremoved', Math.max(...r.removed));
  }
}, 60000);
