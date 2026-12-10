import { it } from 'vitest';
import { simulate, DEFAULT_SIM, rms, AC_CHANNELS, PATTERNS } from '../acSim';
import { fastica, icaSources, icaRemove, corr } from '../../../../lib/dsp/artifactCorrection';
import { rng } from '../../../../lib/dsp/random';
it('ica quality', () => {
  const sim = simulate({ ...DEFAULT_SIM, leak: 0.2 });
  for (const [dec, it] of [[4, 150], [1, 400]] as const) {
    const X = sim.eeg.map((r) => r.filter((_, i) => i % dec === 0));
    const ica = fastica(X, rng(1), it);
    const S = icaSources(ica, sim.eeg);
    const art = { blink: sim.artifacts.blink, vsac: sim.artifacts.vsac, hsac: sim.artifacts.hsac, mL: sim.artifacts.muscleL, mR: sim.artifacts.muscleR };
    const best: string[] = [];
    for (const [name, a] of Object.entries(art)) {
      const rs = S.map((s) => Math.abs(corr(s, a)));
      const k = rs.indexOf(Math.max(...rs));
      best.push(`${name}:c${k} r=${rs[k].toFixed(2)}`);
    }
    // ideal removal: components best matching blink, vsac, hsac
    const excl = [...new Set(['blink', 'vsac', 'hsac'].map((nm) => { const a = (art as any)[nm]; const rs = S.map((s) => Math.abs(corr(s, a))); return rs.indexOf(Math.max(...rs)); }))];
    const Y = icaRemove(ica, sim.eeg, excl);
    let dist = 0; Y.forEach((row, c) => { const d = row.map((v, t) => v - sim.truth[c][t]); let off=0,k=0; for (let t=0;t<d.length;t++) if(!sim.artifactMask[t]){off+=d[t];k++;} off/=k; dist += rms(d.map(v=>v-off), sim.artifactMask, 0); });
    console.log('dec', dec, 'iters', ica.iterations, best.join(' '), 'excl', excl, 'dist', (dist / 19).toFixed(2));
  }
}, 120000);
