import { it } from 'vitest';
import { appendFileSync } from 'node:fs';
const log = (...a: unknown[]) => appendFileSync('/tmp/claude-0/s/893837794733/scratchpad/st/X/num.txt', a.join(' ') + '\n');
import { readFileSync } from 'node:fs';
import { decodeAverages } from '../../../data/erpcore';
import { curveTest, runs } from '../../../../components/demos/stats/TFCurve';

function load(p: string) {
  const meta = JSON.parse(readFileSync(`public/data/erpcore_${p}.json`, 'utf8'));
  const buf = readFileSync(`public/data/erpcore_${p}.bin`);
  const ints = new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2);
  const avg = decodeAverages(meta, ints);
  const diff = avg.data[0].map((subj, s) => subj.map((row, c) => Float64Array.from(row, (v, t) => v - avg.data[1][s][c][t])));
  return { paradigm: p as any, subjects: meta.subjects, channels: meta.channels_mne, times: avg.times, diff };
}
const cfgs: [string, string][] = [['n170', 'PO8'], ['n400', 'CPz'], ['p3', 'Pz'], ['mmn', 'FCz']];
it('curve numbers', () => {
  for (const [p, ch] of cfgs) {
    const d = load(p);
    for (const [E, H, step] of [[0.5, 2, 0.1], [1, 2, 0.1], [0.5, 1, 0.1], [0.5, 2, 1]]) {
      const t0 = performance.now();
      const r = curveTest(d, ch, E, H, step);
      const f = (rr: [number, number][]) => rr.map((x) => `${Math.round(r.times[x[0]])}-${Math.round(r.times[x[1]])}`).join(',');
      log(p, ch, E, H, step, 'tfce', f(runs(Array.from(r.p, (v) => v < 0.05))), 'clu', f(runs(r.clusterSig)), 'crit', r.crit.toFixed(1), 'peak', Math.round(r.times[r.peak]), r.t[r.peak].toFixed(2), 'score', r.score[r.peak].toFixed(1), (performance.now() - t0).toFixed(0), 'ms');
    }
  }
}, 120000);
