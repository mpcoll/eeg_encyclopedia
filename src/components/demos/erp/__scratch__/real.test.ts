import { it } from 'vitest';
import { readFileSync } from 'node:fs';
import { decodeTrials, type ErpcoreTrialsMeta } from '../../../../lib/data/erpcore';
import { analyzeReal, reliabilityCurve, REAL_MEASURES } from '../cmpReal';

it('real', () => {
  const meta = JSON.parse(readFileSync('public/data/erpcore_p3_trials.json', 'utf8')) as ErpcoreTrialsMeta;
  const buf = readFileSync('public/data/erpcore_p3_trials.bin');
  const ints = new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2);
  const d = decodeTrials(meta, ints);
  const subs = d.subjects.map((s) => ({
    rare: s.trials.rare.filter((_, i) => !s.flagged.rare[i]),
    frequent: s.trials.frequent.filter((_, i) => !s.flagged.frequent[i]),
  }));
  for (const [nRare, lowpass] of [[Infinity, false], [Infinity, true], [8, false], [8, true]] as [number, boolean][]) {
    const t0 = performance.now();
    const r = analyzeReal(subs, d.times, meta.sfreq, { nRare, lowpass, seed: 1, nBoot: 100, nSplits: 50, nShuffles: 20 });
    console.log(nRare, lowpass, (performance.now() - t0).toFixed(0), 'ms', r.nUsed);
    for (const row of r.rows) console.log(row.id, row.groupMean.toFixed(2), row.groupSd.toFixed(2), 'sme', row.rmsSme.toFixed(2), 'sh', row.splitHalf.toFixed(2), 'smeRel', row.smeRel.toFixed(2), 'dz', row.dz.toFixed(2), "shuf", row.shuffled.toFixed(2));
  }
  const t0 = performance.now();
  const c = reliabilityCurve(subs, d.times, meta.sfreq, [6, 8, 12, 16, 20, 26], false, 1, 50); const c2 = reliabilityCurve(subs, d.times, meta.sfreq, [6, 8, 12, 16, 20, 26], false, 2, 50); for (const id of REAL_MEASURES) console.log(id, c2.map((x) => x[id].toFixed(2)).join(" "));
  console.log('curve', (performance.now() - t0).toFixed(0), 'ms');
  for (const id of REAL_MEASURES) console.log(id, c.map((x) => x[id].toFixed(2)).join(' '));
  const authors = (meta as any);
});
import { pearson } from '../cmpMeasures';
it('corr', () => {
  const meta = JSON.parse(readFileSync('public/data/erpcore_p3_trials.json', 'utf8')) as ErpcoreTrialsMeta;
  const buf = readFileSync('public/data/erpcore_p3_trials.bin');
  const d = decodeTrials(meta, new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2));
  const subs = d.subjects.map((s) => ({ rare: s.trials.rare.filter((_, i) => !s.flagged.rare[i]), frequent: s.trials.frequent.filter((_, i) => !s.flagged.frequent[i]) }));
  for (const n of [Infinity, 8]) {
    const r = analyzeReal(subs, d.times, meta.sfreq, { nRare: n, lowpass: false, seed: 1, nBoot: 100, nSplits: 50, nShuffles: 20 });
    for (const id of REAL_MEASURES) console.log(n, id, 'r(shuf,score)=', pearson(r.shuffled[id], r.scores[id]).toFixed(2));
  }
});
it('seeds', () => {
  const meta = JSON.parse(readFileSync('public/data/erpcore_p3_trials.json', 'utf8')) as ErpcoreTrialsMeta;
  const buf = readFileSync('public/data/erpcore_p3_trials.bin');
  const d = decodeTrials(meta, new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2));
  const subs = d.subjects.map((s) => ({ rare: s.trials.rare.filter((_, i) => !s.flagged.rare[i]), frequent: s.trials.frequent.filter((_, i) => !s.flagged.frequent[i]) }));
  for (const n of [8, 16]) for (let seed = 1; seed <= 8; seed++) {
    const r = analyzeReal(subs, d.times, meta.sfreq, { nRare: n, lowpass: false, seed, nBoot: 100, nSplits: 50, nShuffles: 5 });
    console.log('N', n, 'seed', seed, r.rows.map((x) => `${x.id} m${x.groupMean.toFixed(1)} sme${x.rmsSme.toFixed(1)} sh${x.splitHalf.toFixed(2)} rel${x.smeRel.toFixed(2)}`).join(' | '));
  }
});
