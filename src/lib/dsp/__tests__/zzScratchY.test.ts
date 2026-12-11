import { it } from 'vitest';
import { simulateOnce } from '../../../components/demos/stats/MMFalsePos';
import { rng, gaussian } from '../random';
it('fpr', () => {
  for (const [sdItem, sdSlope] of [[2, 2], [0, 2], [2, 0], [0, 0]]) {
    const g = gaussian(rng(1001));
    const hits = { f1: 0, int: 0, slope: 0, crossed: 0 } as Record<string, number>;
    const t0 = performance.now();
    const K = 400;
    for (let i = 0; i < K; i++) { const r = simulateOnce({ nSubj: 24, nItems: 12, sdItem, sdSlope }, g); for (const k in r) if ((r as any)[k] < 0.05) hits[k]++; }
    console.log(sdItem, sdSlope, JSON.stringify(Object.fromEntries(Object.entries(hits).map(([k, v]) => [k, v / K]))), 'ms/sim', (performance.now() - t0) / K);
  }
}, 600000);
