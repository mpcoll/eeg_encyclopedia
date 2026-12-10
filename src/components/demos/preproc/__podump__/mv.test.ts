import { it } from 'vitest';
import { readFileSync } from 'fs';
import { decodeAverages } from '../../../../lib/data/erpcore';
import { computeMultiverse, paradigmForks } from '../poMultiverse';
it('mv', () => { const out: string[] = [];
  for (const p of ['ern', 'n2pc', 'p3', 'lrp'] as const) {
    const meta = JSON.parse(readFileSync(`public/data/erpcore_${p}.json`, 'utf8'));
    const buf = readFileSync(`public/data/erpcore_${p}.bin`);
    const ints = new Int16Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
    const full = decodeAverages(meta, ints);
    for (const n of [3, full.meta.subjects.length]) {
      const avg = { ...full, meta: { ...full.meta, subjects: full.meta.subjects.slice(0, n) }, data: full.data.map((c) => c.slice(0, n)) } as any;
      const mv = computeMultiverse(avg, p, paradigmForks(p, avg));
      const dz = mv.stats.map((s) => s.dz);
      out.push([p, n, mv.specs.length, 'authors', mv.stats[0].mean.toFixed(2), mv.stats[0].dz.toFixed(2),
        'dz', Math.min(...dz).toFixed(2), Math.max(...dz).toFixed(2), 'sig', (mv.stats.filter((s) => s.p < 0.05).length / dz.length * 100).toFixed(0) + '%'].join(' '));
    }
  }
require('fs').writeFileSync('/tmp/claude-0/s/893837794733/scratchpad/po/ts_mv.txt', out.join('\n')); });
