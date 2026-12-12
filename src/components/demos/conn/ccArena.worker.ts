/**
 * Web Worker for CCArena: every connectivity measure on CC_REPS simulated recordings per scenario
 * (seconds of computation per scenario on a phone), off the main thread. Receives
 * { u, nEpochs, reps } and posts { id, out } for each scenario in the order of SCENARIOS.
 */
import { MEASURES, SCENARIOS, allMeasures, simulateRecording, type MeasureId } from './ccSim';

self.onmessage = (e: MessageEvent<{ u: { mix: number; coupling: number; lagMs: number }; nEpochs: number; reps: number }>) => {
  const { u, nEpochs, reps } = e.data;
  for (const sc of SCENARIOS) {
    const out = {} as Record<MeasureId, number[]>;
    for (const m of MEASURES) out[m.id] = [];
    for (let k = 0; k < reps; k++) {
      const r = allMeasures(simulateRecording(sc.params(u), nEpochs, 1000 * (k + 1)));
      for (const m of MEASURES) out[m.id].push(r[m.id]);
    }
    self.postMessage({ id: sc.id, out });
  }
};
