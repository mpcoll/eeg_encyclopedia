import { it } from 'vitest';
import { readFileSync, appendFileSync, writeFileSync } from 'node:fs';
import { decodeAverages } from '../../../data/erpcore';
import { pFromNull, signFlips, spatioTemporalAdjacency, tfceScores, toGraph, ttest1samp, Workspace, findClusters } from '../../tfce';
import { tQuantile } from '../../sourceAnalysis';
import { chanTimeRows, ERPCORE_NEIGHBORS, ST_PARADIGMS } from '../../../../components/demos/stats/tfShared';
import { tfceCurveCode, tfceMapCode } from '../../../../components/demos/stats/code/tfce';
const log = (...a: unknown[]) => appendFileSync('/tmp/claude-0/s/893837794733/scratchpad/st/X/map.txt', a.join(' ') + '\n');
function load(p: string) {
  const meta = JSON.parse(readFileSync(`public/data/erpcore_${p}.json`, 'utf8'));
  const buf = readFileSync(`public/data/erpcore_${p}.bin`);
  const avg = decodeAverages(meta, new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2));
  const diff = avg.data[0].map((subj, s) => subj.map((row, c) => Float64Array.from(row, (v, t) => v - avg.data[1][s][c][t])));
  return { paradigm: p as any, subjects: meta.subjects, channels: meta.channels_mne, times: avg.times, diff };
}
it('map', () => {
  writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/st/X/curve_code.py', tfceCurveCode(ST_PARADIGMS[0], 0.5, 2, 0.1));
  writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/st/X/map_code.py', tfceMapCode(ST_PARADIGMS[0], 0.2, 2, 0.6));
  for (const p of ['n170', 'n400', 'p3', 'mmn']) {
    const t0 = performance.now();
    const d = load(p);
    const { X, times } = chanTimeRows(d, 0, 0.6, 2);
    const G = toGraph(spatioTemporalAdjacency(times.length, ERPCORE_NEIGHBORS));
    const thr = tQuantile(0.05, X.length - 1);
    const ws = new Workspace(G.n);
    const opts = { start: 0, step: 0.2, tail: 0 as const };
    const t = ttest1samp(X);
    const raw = tfceScores(t, G, opts, ws);
    const flips = signFlips(X.length, 1000, 0, 1);
    const H0 = [Math.max(...raw)];
    const Hc = [0];
    const mm = (tt: Float64Array) => Math.max(0, ...findClusters(tt, G, thr, 0).map((c) => Math.abs(c.mass)));
    Hc[0] = mm(t);
    for (const f of flips) {
      const tp = ttest1samp(X, f);
      const sc = tfceScores(tp, G, opts, ws);
      H0.push(Math.max(...sc));
      Hc.push(mm(tp));
    }
    const pt = pFromNull(raw, H0, 1);
    const cl = findClusters(t, G, thr, 0);
    const pc = pFromNull(cl.map((c) => Math.abs(c.mass)), Hc, 1);
    const sum = (sig: boolean[]) => {
      const ts = new Set<number>(); const cs = new Set<number>();
      sig.forEach((s, k) => { if (s) { ts.add(Math.floor(k / 28)); cs.add(k % 28); } });
      const a = [...ts].sort((x, y) => x - y);
      return `${sig.filter(Boolean).length} pts ${a.length ? Math.round(times[a[0]] * 1000) + '-' + Math.round(times[a[a.length - 1]] * 1000) : ''} ms ${cs.size} ch`;
    };
    const sigC = new Array(t.length).fill(false);
    cl.forEach((c, i) => { if (pc[i] < 0.05) c.indices.forEach((k) => (sigC[k] = true)); });
    log(p, 'n', X.length, 'T', times.length, 'tfce', sum(Array.from(pt, (v) => v < 0.05)), '| clusters', pc.filter((v) => v < 0.05).length, sum(sigC), '| maxabs t', Math.max(...Array.from(t, Math.abs)).toFixed(2), (performance.now() - t0).toFixed(0), 'ms');
  }
}, 300000);
