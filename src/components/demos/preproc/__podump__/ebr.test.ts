import { it } from 'vitest';
import { readFileSync, writeFileSync } from 'fs';
import { decodeAverages } from '../../../../lib/data/erpcore';
import { baselineOnReal } from '../ebReal';
it('ebr', () => {
  const out: string[] = [];
  for (const p of ['n170','mmn','n2pc','n400','p3','lrp','ern'] as const) {
    const meta = JSON.parse(readFileSync(`public/data/erpcore_${p}.json`, 'utf8'));
    const buf = readFileSync(`public/data/erpcore_${p}.bin`);
    const avg = decodeAverages(meta, new Int16Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)));
    const t0 = Math.round(avg.times[0]*1000);
    const bases: ([number,number]|null)[] = [meta.measurement.baseline_ms, null, [t0, t0+100], [-100, 0], [-50, 0], [-200,0]];
    for (const b of bases) {
      const r = baselineOnReal(avg, p, b);
      out.push([p, JSON.stringify(b), 'base', r.baseDiff.mean.toFixed(2), r.baseDiff.t.toFixed(2), r.baseDiff.p.toFixed(3), 'eff', r.effect.mean.toFixed(2), r.effect.dz.toFixed(2), r.effect.t.toFixed(2), r.effect.p.toExponential(1)].join(' '));
    }
  }
  writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/po/ts_ebr.txt', out.join('\n'));
});
