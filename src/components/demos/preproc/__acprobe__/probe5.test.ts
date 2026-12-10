import { it } from 'vitest';
import { simulate, DEFAULT_SIM } from '../acSim';
import { fitIca, runStrategies, metrics, truthN2 } from '../caStrategies';
it('ica corr', () => {
  const sim = simulate({ ...DEFAULT_SIM, leak: 0.5 });
  const ica = fitIca(sim, 0.5);
  const o = ica.rV.map((v, k) => [k, v, ica.rH[k]]).sort((a, b) => Math.max(b[1], b[2]) - Math.max(a[1], a[2]));
  console.log(o.slice(0, 6).map((x) => x.map((v) => v.toFixed(2)).join(' ')).join('\n'));
  for (const th of [0.5, 0.3]) {
    const ic = fitIca(sim, th);
    for (const k of [5, 10]) {
    const r = runStrategies(sim, ic, { rejectUv: 100, icaThresh: th, asrCutoff: k });
    console.log('th', th, 'k', k, 'trueN2', truthN2(sim, r.truthErp).toFixed(2), 'excl', ic.exclude);
    for (const out of r.outputs) { const m = metrics(sim, out, r.truthErp); console.log(out.id.padEnd(8), 'kept', m.kept, 'Fp1', m.erpErr.Fp1.toFixed(2), 'Fz', m.erpErr.Fz.toFixed(2), 'Pz', m.erpErr.Pz.toFixed(2), 'N2', m.n2.toFixed(2), 'dist', m.distortion.toFixed(2), 'resid', m.residual.toFixed(2)); }
    }
  }
}, 60000);
