import { it } from 'vitest';
import { readFileSync, writeFileSync } from 'fs';
import { decodeRaw, rereference } from '../../../../lib/data/erpcoreRaw';
import { mneFilter } from '../../../../lib/dsp/pipelineFilter';
import { epochRaw } from '../EBEpocher';
import { epocherCode } from '../code/epochingBaseline';
it('epo', () => {
  const meta = JSON.parse(readFileSync('public/data/erpcore_raw_typical.json', 'utf8'));
  const buf = readFileSync('public/data/erpcore_raw_typical.bin');
  const raw = decodeRaw(meta, new Int16Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)));
  const ref = rereference(raw.data, raw.meta.channels, 'p9p10');
  const out: string[] = [];
  const cases: any[] = [['Pz', true, true, true, -0.2, 0.8], ['Pz', true, false, true, -0.2, 0.8], ['Pz', false, true, true, -0.2, 0.8], ['Fz', false, true, false, -0.5, 1.5], ['FP1', true, true, true, -0.1, 2]];
  cases.forEach(([ch, filt, shift, useBase, tmin, tmax], j) => {
    const x = ref[raw.meta.channels.indexOf(ch)];
    const sig = filt ? mneFilter(x, 256, 0.1, 30) : x;
    const e = epochRaw(raw, sig, { tmin, tmax, shift, useBase });
    out.push([j, e.rare.length, e.frequent.length, e.dropped, e.nStim, e.overlap, e.p3.toFixed(3), Math.round(e.peak * 1000)].join(' '));
    writeFileSync(`/tmp/claude-0/s/893837794733/scratchpad/po/epo_${j}.py`, epocherCode({ ch, filt, shift, useBase, tmin, tmax }));
  });
  writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/po/ts_epo.txt', out.join('\n'));
});
