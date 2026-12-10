import { it } from 'vitest';
import { SCENARIOS, MEASURES, simulateRecording, allMeasures, p95 } from '../../../components/demos/conn/ccSim';
it('arena', () => {
  for (const nE of [30]) {
    const u = { mix: 0.5, coupling: 0.3, lagMs: 25 };
    const reps = 20;
    const t0 = performance.now();
    const all: Record<string, Record<string, number[]>> = {};
    for (const sc of SCENARIOS) {
      all[sc.id] = {};
      for (let k = 0; k < reps; k++) {
        const r = allMeasures(simulateRecording(sc.params(u), nE, 1000 * (k + 1)));
        for (const m of MEASURES) (all[sc.id][m.id] ??= []).push(r[m.id]);
      }
    }
    console.log('time per sim ms', ((performance.now() - t0) / (reps * SCENARIOS.length)).toFixed(1));
    const thr: Record<string, number> = {};
    for (const m of MEASURES) thr[m.id] = p95(all.none[m.id]);
    console.log('N', nE, 'measure  ' + SCENARIOS.map((s) => s.id.padStart(9)).join(''));
    for (const m of MEASURES) {
      console.log('ROW', m.short.padEnd(8), SCENARIOS.map((s) => { const v = all[s.id][m.id]; const mean = v.reduce((a, b) => a + b, 0) / v.length; const det = v.filter((x) => x > thr[m.id]).length / v.length; return (mean.toFixed(3) + '/' + det.toFixed(2)).padStart(11); }).join(''));
    }
  }
}, 120000);
