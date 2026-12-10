import { test } from 'vitest';
import { AC_CHANNELS, DEFAULT_SIM, PATTERNS, simulate } from '../acSim';
import { fitIca, metrics, runStrategies, truthN2 } from '../caStrategies';
import { grattonFits } from '../acGratton';
import { eogRegressionApply, eogRegressionFit, icaRemove } from '../../../../lib/dsp/artifactCorrection';
test('sims', () => {
  const sim = simulate({ ...DEFAULT_SIM, leak: 0.3 });
  const ica = fitIca(sim, 0.5, 1);
  console.log('rV', ica.rV.map((v) => v.toFixed(2)).join(' '));
  console.log('rH', ica.rH.map((v) => v.toFixed(2)).join(' '));
  for (const thr of [0.3, 0.5]) {
    const exclude = ica.rV.map((_, k) => k).filter((k) => ica.rV[k] > thr || ica.rH[k] > thr);
    const r = runStrategies(sim, { ...ica, exclude }, { rejectUv: 100, icaThresh: thr, asrCutoff: 5 });
    console.log('thr', thr, 'excl', exclude, 'truthN2', truthN2(sim, r.truthErp).toFixed(2), 'asrSec', r.asrSeconds);
    for (const o of r.outputs) {
      const m = metrics(sim, o, r.truthErp);
      console.log(o.id.padEnd(8), m.kept, m.erpErr.Fp1.toFixed(2), m.erpErr.Fz.toFixed(2), m.erpErr.Pz.toFixed(2), 'n2', m.n2.toFixed(2), 'res', m.residual.toFixed(2), 'dist', m.distortion.toFixed(2));
    }
  }
  // Plochl
  const s2 = simulate({ ...DEFAULT_SIM, stimBlinks: 0, muscleRate: 0, leak: 0 });
  const i2 = fitIca(s2, 0.5, 1);
  const c = AC_CHANNELS.indexOf('Fz');
  const coef = eogRegressionFit([{ eeg: s2.eeg, eog: [s2.eog[0]] }]);
  console.log('plochl coef Fz', coef[c][0].toFixed(3), 'true', PATTERNS.blink[c].toFixed(3), PATTERNS.vsac[c].toFixed(3));
  console.log('plochl rV', i2.rV.map((v) => v.toFixed(2)).join(' '));
  // gratton
  const g = grattonFits(simulate({ ...DEFAULT_SIM, leak: 0.5, blinkRate: 2, stimBlinks: 0.1, saccadeRate: 6, muscleRate: 0 }));
  for (const f of g.fits) console.log('gratton', f.method, f.bBlink[c].toFixed(3), f.bSacc[c].toFixed(3), 'err Fz', f.erpErr.Fz.toFixed(2), 'Pz', f.erpErr.Pz.toFixed(2));
}, 120000);
