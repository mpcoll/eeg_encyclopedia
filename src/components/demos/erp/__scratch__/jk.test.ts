import { test } from 'vitest';
import { rng, gaussian } from '../../../../lib/dsp/random';
import { jackknifeT, leaveOneOut } from '../../../../lib/dsp/erpMeasures';
import { pTwoSided, tTestRel } from '../../../../lib/dsp/stats';
import { CMP_TIMES, simulateAverage } from '../cmpSim';
import { MEASURES, finite, mean, sd } from '../cmpMeasures';

test('jk', () => {
  for (const [dl, sp, n, nt, ns] of [[20, 30, 16, 10, 25], [20, 30, 16, 20, 20], [0, 30, 16, 10, 25], [20, 30, 24, 10, 25]]) {
    const randn = gaussian(rng(4242));
    const out: Record<string, number[]> = {};
    const sig: Record<string, number> = {};
    for (let e = 0; e < 200; e++) {
      const lats = Array.from({ length: n }, () => 0.4 + (sp / 1000) * randn());
      const base = { amp: 10, lat: 0.4, width: 0.07, slow: 0, jitter: 0, nTrials: nt, noise: ns, lowpass: 0 };
      const A = lats.map((l) => simulateAverage({ ...base, lat: l }, randn));
      const B = lats.map((l) => simulateAverage({ ...base, lat: l + dl / 1000 }, randn));
      const la = leaveOneOut(A), lb = leaveOneOut(B);
      for (const k of ['peakLat', 'fpl', 'fal'] as const) {
        const f = MEASURES[k].f; const W = { t0: 0.2, t1: 0.7 };
        const sa: number[] = [], sb: number[] = [];
        for (let i = 0; i < n; i++) { const a = f(A[i], CMP_TIMES, W), b = f(B[i], CMP_TIMES, W); if (isFinite(a) && isFinite(b)) { sa.push(a); sb.push(b); } }
        (out[k + 's'] ??= []).push(mean(sb) - mean(sa)); if (tTestRel(sb, sa).p < 0.05) sig[k + 's'] = (sig[k + 's'] ?? 0) + 1;
        const J = finite(Array.from({ length: n }, (_, i) => f(lb[i], CMP_TIMES, W) - f(la[i], CMP_TIMES, W)));
        const jt = jackknifeT(J); (out[k + 'j'] ??= []).push(jt.mean); if (pTwoSided(jt.t, jt.df) < 0.05) sig[k + 'j'] = (sig[k + 'j'] ?? 0) + 1;
      }
    }
    console.log(`delta ${dl} spread ${sp} n ${n} nt ${nt} ns ${ns}: ` + Object.keys(out).map((k) => `${k} ${mean(out[k]).toFixed(1)}±${sd(out[k]).toFixed(1)} ${((sig[k] ?? 0) / 2).toFixed(0)}%`).join(' | '));
  }
});
