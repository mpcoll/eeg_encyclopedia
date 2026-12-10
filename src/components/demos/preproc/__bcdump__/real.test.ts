import { test } from 'vitest';
import { readFileSync, appendFileSync, writeFileSync } from 'node:fs';
const OUT = '/tmp/claude-0/s/893837794733/scratchpad/bcqa/real_metrics.txt';
const log = (...a: unknown[]) => appendFileSync(OUT, a.map((x) => (typeof x === 'string' ? x : JSON.stringify(x))).join(' ') + '\n');
import { decodeRaw } from '../../../../lib/data/erpcoreRaw';
import { highpass, lowpass, median } from '../../../../lib/dsp/badChannels';
import { flagsOf, metricsOf, prepFilter, refSignal, scalpOf, subtract, PREP_THRESHOLDS } from '../bcReal';

const load = (l: string) => {
  const meta = JSON.parse(readFileSync(`public/data/erpcore_raw_${l}.json`, 'utf8'));
  const b = readFileSync(`public/data/erpcore_raw_${l}.bin`);
  return decodeRaw(meta, new Int16Array(b.buffer, b.byteOffset, b.byteLength / 2));
};
test('real metrics', () => {
  writeFileSync(OUT, '');
  for (const l of ['badchan', 'typical']) {
    const s = scalpOf(load(l));
    const { hp, lp } = prepFilter(s);
    for (const ref of ['p9p10', 'average', 'none', 'median'] as const) {
      let H: Float64Array[], L: Float64Array[];
      if (ref === 'median') {
        const med = Float64Array.from(hp[0], (_, t) => median(hp.map((c) => c[t])));
        H = subtract(hp, med);
        L = H.map((c) => lowpass(c, s.fs));
      } else {
        H = subtract(hp, refSignal(hp, s.names, ref));
        L = subtract(lp, refSignal(lp, s.names, ref));
      }
      const m = { ...metricsOf(H, L, s.fs, 0.4), predFrac: null };
      const f = flagsOf(m, PREP_THRESHOLDS);
      const top = (v: number[], k = 5) => v.map((x, i) => [s.names[i], +x.toFixed(3)] as const).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, k);
      log(l, ref, 'dev', s.names.filter((_, i) => f.deviation[i]), 'hf', s.names.filter((_, i) => f.hf[i]), 'corr', s.names.filter((_, i) => f.corr[i]));
      log('   devZ', JSON.stringify(top(m.devZ)), 'hfZ', JSON.stringify(top(m.hfZ)), 'corr', JSON.stringify(top(m.corrFrac, 8)));
    }
  }
}, 120000);

import { interpOne } from '../BCInterpolation';
import { bandpass } from '../../../../lib/dsp/badChannels';
test('interp', () => {
  const s = scalpOf(load('typical'));
  const x = s.x.map((c) => bandpass(c, s.fs, 0, 1, 40, 50));
  for (const [t, k] of [['C3', 0], ['Cz', 3]] as const) {
    const i = s.names.indexOf(t);
    const r = interpOne(x, s, i, k);
    const all = s.names.map((_, j) => interpOne(x, s, j, k).relErr).sort((a, b) => a - b);
    log('interp', t, k, r.r.toFixed(3), r.relErr.toFixed(3), 'median', ((all[14] + all[15]) / 2).toFixed(3), 'max', all[29].toFixed(3));
  }
}, 120000);
