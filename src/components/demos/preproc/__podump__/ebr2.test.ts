import { it } from 'vitest';
import { readFileSync, writeFileSync } from 'fs';
import { decodeAverages } from '../../../../lib/data/erpcore';
import { baselineOnReal, EB_LATERAL } from '../ebReal';
import { baselineRealCode } from '../code/epochingBaseline';
it('ebr2', () => {
  const out: string[] = [];
  const cases: any[] = [['lrp','LRP',[-200,0]],['ern','ERN',[-400,-200]],['p3','P3',[-100,0]]];
  for (const [p, py, b] of cases) {
    const meta = JSON.parse(readFileSync(`public/data/erpcore_${p}.json`, 'utf8'));
    const buf = readFileSync(`public/data/erpcore_${p}.bin`);
    const full = decodeAverages(meta, new Int16Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)));
    const avg = { ...full, meta: { ...full.meta, subjects: full.meta.subjects.slice(0, 3) }, data: full.data.map((c) => c.slice(0, 3)) } as any;
    const r = baselineOnReal(avg, p, b);
    out.push([p, r.baseDiff.mean.toFixed(2), r.baseDiff.dz.toFixed(2), r.effect.mean.toFixed(2), r.effect.dz.toFixed(2)].join(' '));
    writeFileSync(`/tmp/claude-0/s/893837794733/scratchpad/po/ebr_${p}.py`, baselineRealCode(py, p, b, meta.measurement.window_ms, EB_LATERAL[p as 'lrp']));
  }
  writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/po/ts_ebr2.txt', out.join('\n'));
});
