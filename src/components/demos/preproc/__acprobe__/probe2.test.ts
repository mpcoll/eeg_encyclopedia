import { it } from 'vitest';
import { simulate, DEFAULT_SIM } from '../acSim';
import { fitIca, runStrategies, metrics, truthN2 } from '../caStrategies';
it('arena', () => {
  for (const leak of [0, 0.3]) {
    const sim = simulate({ ...DEFAULT_SIM, leak });
    let t0 = performance.now();
    const ica = fitIca(sim, 0.5);
    const tIca = performance.now() - t0;
    t0 = performance.now();
    const r = runStrategies(sim, ica, { rejectUv: 100, icaThresh: 0.5, asrCutoff: 20 });
    console.log('leak', leak, 'ica ms', tIca.toFixed(0), 'iters', ica.ica.iterations, 'excl', ica.exclude, 'rV', ica.exclude.map((k) => ica.rV[k].toFixed(2)), 'run ms', (performance.now() - t0).toFixed(0), 'asr sec', r.asrSeconds, 'trueN2', truthN2(sim, r.truthErp).toFixed(2));
    for (const o of r.outputs) { const m = metrics(sim, o, r.truthErp); console.log(o.id.padEnd(8), 'kept', m.kept, 'Fp1', m.erpErr.Fp1.toFixed(2), 'Fz', m.erpErr.Fz.toFixed(2), 'Pz', m.erpErr.Pz.toFixed(2), 'N2', m.n2.toFixed(2), 'dist', m.distortion.toFixed(2), 'resid', m.residual.toFixed(2)); }
  }
}, 60000);
