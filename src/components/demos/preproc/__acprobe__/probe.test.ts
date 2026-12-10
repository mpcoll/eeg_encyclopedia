import { it } from 'vitest';
import { PATTERNS, AC_CHANNELS, simulate, DEFAULT_SIM, rms } from '../acSim';
it('probe', () => {
  console.log(AC_CHANNELS.map((c, i) => `${c} b${PATTERNS.blink[i].toFixed(2)} v${PATTERNS.vsac[i].toFixed(2)} h${PATTERNS.hsac[i].toFixed(2)} mL${PATTERNS.muscleL[i].toFixed(2)}`).join('\n'));
  const t0 = performance.now();
  const s = simulate(DEFAULT_SIM);
  console.log('sim ms', performance.now() - t0, 'events', s.events.length);
  console.log('truth rms', s.truth.map((r) => rms(r).toFixed(1)).join(' '));
  console.log('artifact frac', s.artifactMask.reduce((a, b) => a + b, 0) / s.n);
});
