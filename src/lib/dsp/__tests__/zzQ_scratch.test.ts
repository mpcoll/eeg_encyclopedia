import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'vitest';
import { decodeTrials } from '../../data/erpcore';
import { groupMean, olsMany } from '../mixedModel';
import { stDesign, stSubjects } from '../../../components/demos/glm/stData';
import { crossvalCurve, fitFromCovs, haufePatternsFull, nestedCrossval, pearson, predict, trfCovs, weightsByLag, type TrfTrial } from '../trf';
import { simulateForward, simulateMulti, speechTopography, trueKernel } from '../trfSim';
import { TRF_LAMBDAS, share } from '../../../components/demos/glm/trfShared';
const root = resolve(__dirname, '../../../../');
const meta = JSON.parse(readFileSync(resolve(root, 'public/data/erpcore_p3_trials.json'), 'utf8'));
const buf = readFileSync(resolve(root, 'public/data/erpcore_p3_trials.bin')) as unknown as Uint8Array;
const data = decodeTrials(meta, new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2));
const tMs = Array.from(data.times, (t) => t * 1000);
it('st', () => {
  const subs = stSubjects(data);
  const B = subs.map((s) => { const { X, p } = stDesign(s, 'cond*rt'); return olsMany(X, s.trials, p); });
  const ti = tMs.findIndex((t) => Math.abs(t - 301) < 4);
  console.log('ST same sign at', tMs[ti], B.filter((b) => b[ti][2] < 0).length, 'n trials total', subs.reduce((a, s) => a + s.cond.length, 0));
  const tj = tMs.reduce((b, t, i) => (Math.abs(t - 613) < Math.abs(tMs[b] - 613) ? i : b), 0);
  const g = groupMean(B.map((b) => b[tj][2])); console.log('RT at', tMs[tj], g.estimate, g.t, B.filter((b) => b[tj][2] > 0).length);
  // kutas
  const trials: { x: Float64Array; rt: number }[] = [];
  for (const s of subs) s.trials.forEach((x, i) => s.cond[i] > 0 && trials.push({ x, rt: s.rt[i] }));
  const idx = trials.map((_, i) => i).sort((a, b) => trials[a].rt - trials[b].rt || a - b);
  const n = idx.length; const nb = 5; let start = 0;
  const out: number[][] = [];
  for (let b = 0; b < nb; b++) {
    const size = Math.floor(n / nb) + (b < n % nb ? 1 : 0);
    const avg = new Float64Array(128);
    for (let i = start; i < start + size; i++) for (let t = 0; t < 128; t++) avg[t] += trials[idx[i]].x[t] / size;
    const r = idx.slice(start, start + size).map((i) => trials[i].rt);
    const med = size % 2 ? r[(size - 1) / 2] : (r[size / 2 - 1] + r[size / 2]) / 2;
    let k = -1; for (let t = 0; t < 128; t++) if (tMs[t] >= 200 && tMs[t] <= 700 && (k < 0 || avg[t] > avg[k])) k = t;
    out.push([med, tMs[k], avg[k]]); start += size;
  }
  console.log('kutas n', n, JSON.stringify(out.map((o) => o.map((v) => +v.toFixed(2)))));
});
it('trf', () => {
  const sim = simulateForward({ nTrials: 6, trialSec: 30, fs: 64, snrDb: -20, seed: 1 });
  const c = trfCovs(sim.trials, -0.1, 0.5, 64, 1);
  const cv = crossvalCurve(c, sim.trials, TRF_LAMBDAS); const best = cv.indexOf(Math.max(...cv));
  const nest = nestedCrossval(c, sim.trials, TRF_LAMBDAS);
  let ceil = 0; sim.trials.forEach((tr, i) => (ceil += pearson(tr.response[0], sim.clean[i]) / 6));
  const truth = trueKernel(c.lags.map((l) => l / 64));
  const sh = (li: number) => { const W = fitFromCovs(c, [0, 1, 2, 3, 4, 5], TRF_LAMBDAS[li]); return pearson(weightsByLag(W, 1, c.lags.length, 1)[0].map((r) => r[0]), truth).toFixed(3); };
  console.log('fwd best', TRF_LAMBDAS[best], cv[best].toFixed(4), 'nested', nest.r.toFixed(4), nest.chosen.join(','), 'ceil', ceil.toFixed(4), 'shape', [0, 4, 6, 8, 10, 12, 16].map((i) => `${TRF_LAMBDAS[i]}:${sh(i)}`).join(' '));
  for (const [snr, interf] of [[-15, 30], [-15, 0], [-25, 30]]) {
    const s2 = simulateMulti({ nTrials: 10, trialSec: 60, fs: 32, snrDb: snr, interfDb: interf, seed: 2 });
    const c2 = trfCovs(s2.trials, 0, 0.25, 32, -1);
    const train = [0, 1, 2, 3, 4, 5, 6, 7];
    const cv2 = crossvalCurve(c2, s2.trials, TRF_LAMBDAS, train); const b2 = cv2.indexOf(Math.max(...cv2));
    const W = fitFromCovs(c2, train, TRF_LAMBDAS[b2]);
    let rt = 0; for (const i of [8, 9]) rt += pearson(predict(s2.trials[i].response, c2.lags, W, 1, 32)[0], s2.trials[i].stimulus[0]) / 2;
    const pat = haufePatternsFull(c2, train, W);
    const li = pat.lagsMs.findIndex((l) => Math.abs(l - 188) < 1);
    const w = Array.from({ length: 16 }, (_, ch) => W[1 + (c2.lags.length - 1 - li) * 16 + ch]);
    const p = pat.pattern.map((r) => r[li]);
    const F = [0, 1, 2, 6];
    console.log('bwd', snr, interf, 'λ', TRF_LAMBDAS[b2], 'r', rt.toFixed(3), 'lag', pat.lagsMs[li], 'share w', share(w, F).toFixed(2), 'p', share(p, F).toFixed(2), 's', share(speechTopography(), F).toFixed(2), 'r w', pearson(w, speechTopography()).toFixed(2), 'r p', pearson(p, speechTopography()).toFixed(2));
  }
  for (const [snr, g] of [[-30, 0.5], [-30, 0], [-30, 1], [-20, 0.5]]) {
    const sim3 = simulateMulti({ nTrials: 12, trialSec: 60, fs: 32, snrDb: snr, interfDb: 20, seed: 3, ignoredGain: g });
    const att: TrfTrial[] = sim3.trials.map((t) => ({ stimulus: [t.stimulus[0]], response: t.response }));
    const c3 = trfCovs(att, 0, 0.25, 32, -1);
    const SEGS = [1, 2, 5, 10, 20, 30, 60]; const hits = SEGS.map(() => 0); const cnt = SEGS.map(() => 0); let ra = 0, ri = 0;
    for (let i = 0; i < 12; i++) {
      const W = fitFromCovs(c3, att.map((_, j) => j).filter((j) => j !== i), 1);
      const rec = predict(att[i].response, c3.lags, W, 1, 32)[0];
      ra += pearson(rec, sim3.trials[i].stimulus[0]) / 12; ri += pearson(rec, sim3.trials[i].stimulus[1]) / 12;
      SEGS.forEach((L, k) => { const n = L * 32; for (let s = 0; s + n <= rec.length; s += n) { if (pearson(rec.subarray(s, s + n), sim3.trials[i].stimulus[0].subarray(s, s + n)) > pearson(rec.subarray(s, s + n), sim3.trials[i].stimulus[1].subarray(s, s + n))) hits[k]++; cnt[k]++; } });
    }
    console.log('att', snr, g, 'ra', ra.toFixed(3), 'ri', ri.toFixed(3), SEGS.map((L, k) => `${L}:${Math.round((100 * hits[k]) / cnt[k])}`).join(' '));
  }
});
