import { it } from 'vitest';
import { writeFileSync } from 'fs';
import { runEstimator, summarize, medianRelSD, biasDb, type EstimatorSpec } from '../estimatorMC';
import { csRealizations, csTruth, CS_SFREQ } from '../../../components/demos/spectral/csSignal';
it('explore', () => {
  let out = '';
  for (const steep of [true, false]) for (const T of [4, 16]) {
    const xs = csRealizations(steep, T, 48, 7);
    const truth = csTruth(steep);
    const specs: [string, EstimatorSpec][] = [
      ['pg boxcar', { kind: 'periodogram', window: 'boxcar' }],
      ['pg hann', { kind: 'periodogram', window: 'hann' }],
      ['pg hamming', { kind: 'periodogram', window: 'hamming' }],
      ['w 2s hann 50 mean', { kind: 'welch', segSec: 2, overlap: 0.5, window: 'hann', average: 'mean' }],
      ['w 2s hann 50 med', { kind: 'welch', segSec: 2, overlap: 0.5, window: 'hann', average: 'median' }],
      ['w 2s hamming 0', { kind: 'welch', segSec: 2, overlap: 0, window: 'hamming', average: 'mean' }],
      ['w 0.5s hann 50', { kind: 'welch', segSec: 0.5, overlap: 0.5, window: 'hann', average: 'mean' }],
      ['w 1s hann 50', { kind: 'welch', segSec: 1, overlap: 0.5, window: 'hann', average: 'mean' }],
      ['mt 1', { kind: 'multitaper', bandwidth: 1, adaptive: false }],
      ['mt 2', { kind: 'multitaper', bandwidth: 2, adaptive: false }],
      ['mt 4', { kind: 'multitaper', bandwidth: 4, adaptive: false }],
      ['mt 2 ad', { kind: 'multitaper', bandwidth: 2, adaptive: true }],
      ['mt 4 ad', { kind: 'multitaper', bandwidth: 4, adaptive: true }],
    ];
    out += `\nsteep=${steep} T=${T}\n`;
    for (const [name, sp] of specs) {
      const run = runEstimator(xs, CS_SFREQ, sp);
      const s = summarize(run, truth);
      const f = (v: number) => v.toFixed(2);
      const pk = biasDb(s, run, 10, 10), hf = biasDb(s, run, 52, 62), lf = biasDb(s, run, 1, 3), tr = biasDb(s, run, 14, 17), b21 = biasDb(s, run, 21, 21);
      out += `${name.padEnd(20)} K=${String(run.k).padStart(3)} enbw=${f(run.enbwHz)} relSD=${f(medianRelSD(s, 2, 55))} pk=${f(pk.db)}±${f(pk.se)} b21=${f(b21.db)} lf=${f(lf.db)} trough=${f(tr.db)} hf=${f(hf.db)} ms=${run.msPer.toFixed(2)}\n`;
    }
  }
  writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/forks/cs/explore.txt', out);
}, 120000);
